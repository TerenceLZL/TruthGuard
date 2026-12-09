"""Five independent training rounds on the user-supplied test folds."""
from pathlib import Path

import torch

from .common import digest, prediction_output, read_json, seed_all, select_device, write_json, write_jsonl
from .data import load_folds, partition, split_report
from .encoding import encode_rows, encoder_hashes
from .evidence import VOCAB, VOCAB_HASH
from .metrics import summarize_folds
from .models import ChainClassifier
from .training import Corpus, evaluate_policies, fit_classifier, policy_settings, train_q


def run_fold(args, number, folds, cache, root):
    out = root / f"fold_{number}"
    train, test_rows = partition(folds, number, args.seed)
    split = split_report(train, test_rows)
    write_json(out / "split.json", split)
    write_jsonl(out / "roles.jsonl", [{k: r[k] for k in ("id", "fold", "role", "label", "body_hash")}
                                       for r in train + test_rows])
    device = select_device(args.device)
    base = Corpus(train, cache)
    settings = policy_settings(args)
    seed_all(args.seed + 1)
    detector, history = fit_classifier(base, ChainClassifier(base.width), base.ids({"detector"}), args)
    detector.eval().requires_grad_(False)
    write_json(out / "classifier_training.json", history)
    torch.save(detector.state_dict(), out / "classifier.pt")

    seed_all(args.seed + 1000)
    q, history = train_q(base, detector, args)
    torch.save(q.state_dict(), out / "q.pt")
    write_json(out / "q_training.json", history)

    # Only frozen models see the original held-out rows. No early stopping or tuning.
    test = Corpus(test_rows, cache)
    ids = test.ids({"test"})
    rl_chains = []
    metrics, predictions = evaluate_policies(test, detector, q, ids, device, args.seed,
                                             budget=settings["budget"], cost=settings["cost"], rl_chains=rl_chains)
    result = {"dataset": args.dataset, "held_out_fold": number, "test_evaluated": True,
              "metrics": metrics, "config": vars(args), "split_hash": split["split_hash"],
              "vocab_hash": VOCAB_HASH, "encoder_model_files": base.manifest["model_files"]}
    write_json(out / "test.json", result)
    write_jsonl(out / "test_predictions.jsonl", [
        {"id": row["id"], "group_id": row["group_id"], "label": row["label"], "fold": number,
         "probabilities": {method: values[i] for method, values in predictions.items()},
         **prediction_output(rl_chains[i], predictions["rl"][i])}
        for i, row in enumerate(test_rows)])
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
    if args.cache and m["model_files"] != encoder_hashes(args.model):
        raise ValueError("Encoder files do not match the supplied feature cache")
    for number in range(1, 6):
        run_fold(args, number, folds, cache, root)
    summary = summarize_folds([read_json(root / f"fold_{i}" / "test.json")["metrics"] for i in range(1, 6)])
    report = {"dataset": args.dataset, "folds": 5, "sd_ddof": 1, "metrics": summary}
    write_json(root / "summary.json", report)
    return report
