"""Five independent training rounds on the user-supplied test folds."""
import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from .behavior_augmentation import TRAIN_OPERATORS, fit_behavior_groups, mutate_surface, select_variants
from .common import digest, read_json, seed_all, select_device, write_json, write_jsonl
from .data import load_folds, partition, split_report
from .encoding import encode_rows
from .evidence import VOCAB, VOCAB_HASH
from .metrics import classification_metrics, summarize_folds
from .models import ChainClassifier, TextClassifier
from .training import Corpus, evaluate_policies, fit_classifier, policy_settings, predict_text, sequences, train_q

def generate_candidates(train, seed):
    for row in train:
        if row["role"] not in {"detector", "rl"} or "parent_id" in row:
            raise ValueError("Expected original training mail")
        for op in TRAIN_OPERATORS:
            variant = mutate_surface(row, op, seed)
            if variant is not None:
                yield variant


@torch.inference_mode()
def reference_losses(reference, variants, ids, device):
    values = []
    for start in range(0, len(ids), 128):
        b, e, a, y = variants.batch(ids[start:start + 128], device)
        logits = reference(b, e, sequences(a, None, "all"))
        values.extend(binary_cross_entropy_with_logits(logits, y, reduction="none").cpu().tolist())
    return np.asarray(values)


def augmented_corpus(base, variants, selected, repeat):
    combined = copy.copy(base)
    parents = {r["id"]: i for i, r in enumerate(base.rows)}
    selected = np.array(selected, dtype=np.int64)
    original = []
    for i in selected:
        row = variants.rows[i]
        j = parents[row["parent_id"]]
        if row["role"] not in {"detector", "rl"} or any(
                row[k] != base.rows[j][k] for k in ("role", "group_id", "label", "fold")):
            raise ValueError("Training variant crossed a parent, role, label or fold")
        original.append(j)
    src, ix = (base, np.array(original, dtype=np.int64)) if repeat else (variants, selected)
    combined.rows = base.rows + [src.rows[i] for i in ix]
    for name in ("body", "spans", "available", "labels"):
        setattr(combined, name, torch.cat([getattr(base, name), getattr(src, name)[ix]], dim=0))
    combined.roles = np.array([r["role"] for r in combined.rows])
    return combined


def select_pool(variants, feedback, groups, arm, seed):
    selected, records = [], []
    for role, cap in (("detector", 384), ("rl", 192)):
        ids, losses = feedback[role]
        rows = [variants.rows[i] for i in ids]
        per_label = [len({r["group_id"] for r in rows if r["label"] == y}) for y in (0, 1)]
        budget = min(cap, 2 * min(per_label))
        chosen = select_variants(rows, budget, groups["type_to_group"], seed, grouped="grouped" in arm,
                                 scores=losses if "hard" in arm else None)
        selected.extend(ids[chosen])
        for j in chosen:
            row = rows[j]
            records.append({**{k: row[k] for k in ("id", "parent_id", "role", "label", "group_id",
                                                     "operator", "target_type", "mutation")},
                            "target_name": VOCAB[row["target_type"]][0],
                            "cue_group": groups["type_to_group"][row["target_type"]],
                            "reference_bce": float(losses[j]), "use_original_instead": arm == "clean_repeat"})
    return selected, records


def run_fold(args, number, folds, cache, root):
    out = root / f"fold_{number}"
    train, test_rows = partition(folds, number, args.seed)
    split = split_report(train, test_rows)
    write_json(out / "split.json", split)
    write_jsonl(out / "roles.jsonl", [{k: r[k] for k in ("id", "fold", "role", "label", "body_hash")}
                                       for r in train + test_rows])
    device = select_device(args.device)
    base = Corpus(train, cache)
    detector_ids = base.ids({"detector"})
    seed_all(args.seed)
    reference, history = fit_classifier(base, ChainClassifier(base.width), detector_ids, args, chain=True)
    reference.eval().requires_grad_(False)
    write_json(out / "reference_training.json", history)
    torch.save(reference.state_dict(), out / "reference_classifier.pt")
    groups = fit_behavior_groups(base)
    write_json(out / "behavior_groups.json", groups)
    candidates = list(generate_candidates(train, args.seed))
    variant_cache = out / "candidate_cache"
    encode_rows(args, candidates, variant_cache)
    variants = Corpus(candidates, variant_cache)
    if base.manifest["model_files"] != variants.manifest["model_files"]:
        raise ValueError("Original and variant encoder weights differ")
    feedback = {}
    for role in ("detector", "rl"):
        ids = variants.ids({role})
        feedback[role] = (ids, reference_losses(reference, variants, ids, device))
    write_jsonl(out / "candidate_index.jsonl", (
        {**{k: variants.rows[i][k] for k in ("id", "parent_id", "role", "label", "group_id",
                                               "target_type", "operator", "mutation")},
         "reference_bce": float(loss)}
        for ids, losses in feedback.values() for i, loss in zip(ids, losses)))
    del reference

    text = None
    settings = policy_settings(args)
    for arm in args.arms:
        arm_out = out / arm
        selected, records = select_pool(variants, feedback, groups, arm, args.seed)
        write_jsonl(arm_out / "selection.jsonl", records)
        corpus = augmented_corpus(base, variants, selected, arm == "clean_repeat")
        seed_all(args.seed + 1)
        detector, history = fit_classifier(corpus, ChainClassifier(base.width), corpus.ids({"detector"}),
                                           args, chain=True)
        detector.eval().requires_grad_(False)
        write_json(arm_out / "classifier_training.json", history)
        torch.save(detector.state_dict(), arm_out / "classifier.pt")
        seed_all(args.seed + 1000)
        q, history = train_q(corpus, detector, args)
        torch.save(q.state_dict(), arm_out / "q.pt")
        write_json(arm_out / "q_training.json", history)
        del corpus
        if text is None:
            # The text-only comparison retains the original method's full outer training pool.
            seed_all(args.seed)
            text, history = fit_classifier(base, TextClassifier(base.width), base.ids({"detector", "rl"}), args)
            write_json(out / "text_training.json", history)
            torch.save(text.state_dict(), out / "text.pt")
        # Only frozen models see the original held-out rows. No early stopping or tuning.
        test = Corpus(test_rows, cache)
        ids = test.ids({"test"})
        metrics, predictions = evaluate_policies(test, detector, q, ids, device, args.seed,
                                                  budget=settings["budget"], cost=settings["cost"])
        predictions["minilm_text"] = predict_text(text, test, ids, device).tolist()
        metrics["minilm_text"] = classification_metrics(test.labels.numpy(), predictions["minilm_text"])
        result = {"dataset": args.dataset, "held_out_fold": number, "arm": arm, "test_evaluated": True,
                  "metrics": metrics, "config": vars(args), "split_hash": split["split_hash"],
                  "vocab_hash": VOCAB_HASH, "encoder_model_files": base.manifest["model_files"]}
        write_json(arm_out / "test.json", result)
        write_jsonl(arm_out / "test_predictions.jsonl", [
            {"id": row["id"], "group_id": row["group_id"], "label": row["label"], "fold": number,
             "probabilities": {method: values[i] for method, values in predictions.items()}}
            for i, row in enumerate(test_rows)])
        del test
    print(f"{args.dataset} | held-out fold {number} complete", flush=True)


def run(args):
    folds = load_folds(args.data, args.dataset)
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "protocol.json", {"dataset": args.dataset, "config": vars(args),
               "aggregation": "unweighted mean and sample standard deviation over the five held-out folds",
               "vocabulary": [{"name": n, "description": d, "regex": p} for n, d, p in VOCAB]})
    torch.set_num_threads(args.threads)
    rows = [r for fold in folds for r in fold]
    cache = Path(args.cache) if args.cache else root / "original_cache"
    if not args.cache:
        encode_rows(args, rows, cache)
    m = read_json(cache / "manifest.json")
    if (m["vocab_hash"] != VOCAB_HASH or m["embedding_size"] != 384 or m["limit"]
            or m["extractor"] != "extract"
            or m["content_hash"] != digest("\n".join(r["id"] + ":" + r["body_hash"] for r in rows))):
        raise ValueError("Original feature cache does not match the five files or cue rules")
    for number in range(1, 6):
        run_fold(args, number, folds, cache, root)
    summary = {arm: summarize_folds([read_json(root / f"fold_{i}" / arm / "test.json")["metrics"]
                                     for i in range(1, 6)]) for arm in args.arms}
    report = {"dataset": args.dataset, "folds": 5, "sd_ddof": 1, "arms": summary}
    write_json(root / "summary.json", report)
    return report
