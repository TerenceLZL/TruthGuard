"""Post-training tab-stress, normalized matching and paired clean comparisons for one fold."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import torch

from phishing_chain.paired_metrics import paired, convert
from phishing_chain.behavior_augmentation import STRESS_OPERATOR, mutate_surface
from phishing_chain.common import read_json, read_jsonl, write_json, write_jsonl
from phishing_chain.data import load_folds, partition, split_report
from phishing_chain.encoding import encode_rows
from phishing_chain.evidence import extract
from phishing_chain.metrics import classification_metrics
from phishing_chain.models import ChainClassifier, DuelingQ
from phishing_chain.surface_normalization import extract_normalized
from phishing_chain.training import Corpus, evaluate_policies


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Completed dataset run")
    p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tfidf", type=Path, help="Optional matching TF-IDF CV run")
    args = p.parse_args()
    fold = args.root / f"fold_{args.fold}"
    config = SimpleNamespace(**read_json(args.root / "protocol.json")["config"])
    train, clean = partition(load_folds(config.data, config.dataset), args.fold, config.seed)
    if split_report(train, clean)["split_hash"] != read_json(fold / "split.json")["split_hash"]:
        raise ValueError("Input fold files changed")
    # Restrict this diagnostic to already evaluated frozen checkpoints.
    for arm in config.arms:
        if not read_json(fold / arm / "test.json")["test_evaluated"]:
            raise ValueError("Complete fold training and clean test evaluation first")
    args.output.mkdir(parents=True, exist_ok=False)
    stress = [v for r in clean if (v := mutate_surface(r, STRESS_OPERATOR, config.seed, held_out_stress=True))]
    clean_ix = {r["id"]: i for i, r in enumerate(clean)}
    paired_ix = [clean_ix[r["parent_id"]] for r in stress]
    report = {"fold": args.fold, "clean_count": len(clean), "stress_count": len(stress), "conditions": {}}
    if args.tfidf:
        model = joblib.load(args.tfidf / f"fold_{args.fold}" / "model.joblib")
        report["tfidf"] = {}
        for name, rows in (("clean", clean), ("paired_clean", [clean[i] for i in paired_ix]), ("stress", stress)):
            if rows:
                prob = model.predict_proba([r["body"] for r in rows])[:, 1]
                report["tfidf"][name] = classification_metrics([r["label"] for r in rows], prob)
    torch.set_num_threads(config.threads)
    rows = clean + stress
    for name, extractor in (("literal", extract), ("normalized", extract_normalized)):
        cache = args.output / (name + "_cache")
        encode_rows(config, rows, cache, extractor=extractor)
        corpus = Corpus(rows, cache)
        for arm in config.arms:
            model_dir = fold / arm
            saved = read_json(model_dir / "test.json")
            if saved["encoder_model_files"] != corpus.manifest["model_files"]:
                raise ValueError("Encoder changed since training")
            f = ChainClassifier(corpus.width).eval()
            q = DuelingQ(corpus.width + f.hidden + 2 * corpus.k + 2, corpus.k + 1, dueling=not config.no_dueling).eval()
            for m, file in ((f, "classifier.pt"), (q, "q.pt")):
                m.load_state_dict(torch.load(model_dir / file, weights_only=True, map_location="cpu"))
            result, predictions = {}, {}
            for scope, ids in (("clean", np.arange(len(clean))), ("stress", np.arange(len(clean), len(rows)))):
                if not len(ids):
                    continue
                metrics, prob = evaluate_policies(corpus, f, q, ids, torch.device("cpu"), config.seed,
                                                   budget=config.selection_budget, cost=config.selection_cost)
                result[scope] = metrics
                predictions[scope] = [{"id": rows[i]["id"], "parent_id": rows[i].get("parent_id"),
                    "label": rows[i]["label"], "group_id": rows[i]["group_id"],
                    "probabilities": {k: v[j] for k, v in prob.items()}} for j, i in enumerate(ids)]
                write_jsonl(args.output / arm / f"{name}_{scope}_predictions.jsonl", predictions[scope])
            if stress:
                pairs = [predictions["clean"][i] for i in paired_ix]
                result["paired_clean_vs_stress"] = paired(convert(pairs), convert(predictions["stress"], parent=True))
                if name == "normalized":
                    literal = read_jsonl(args.output / arm / "literal_stress_predictions.jsonl")
                    result["literal_vs_normalized_stress"] = paired(convert(literal), convert(predictions["stress"]))
            report["conditions"].setdefault(arm, {})[name] = result
    write_json(args.output / "result.json", report)


if __name__ == "__main__":
    main()
