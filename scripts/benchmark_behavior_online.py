"""Batch-one latency for the completed neural conditions and an optional TF-IDF run."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import joblib
import numpy as np
from phishing_chain.common import read_json, write_json
from phishing_chain.data import load_folds, partition


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--tfidf", type=Path)
    args = p.parse_args()
    cfg = read_json(args.root / "protocol.json")["config"]
    args.output.mkdir(parents=True, exist_ok=False)
    reports = {}
    for arm in cfg["arms"]:
        result = args.output / (arm + ".json")
        subprocess.run([sys.executable, str(Path(__file__).with_name("benchmark_online.py")),
                        "--run", str(args.root / f"fold_{args.fold}" / arm), "--dataset", cfg["dataset"],
                        "--data", cfg["data"], "--model", cfg["model"], "--encoder-device", cfg["encoder_device"],
                        "--policy-device", cfg["device"], "--n", str(args.n), "--output", str(result)], check=True)
        reports[arm] = read_json(result)
    if args.tfidf:
        model = joblib.load(args.tfidf / f"fold_{args.fold}" / "model.joblib")
        _, rows = partition(load_folds(cfg["data"], cfg["dataset"]), args.fold, cfg["seed"])
        rng = np.random.default_rng(42)
        inputs = [json.dumps({"id": rows[i]["id"], "body": rows[i]["body"]})
                  for i in rng.permutation(len(rows))[:args.n]]

        def classify(raw):
            item = json.loads(raw)
            return json.dumps({"id": item["id"], "probability": float(model.predict_proba([item["body"]])[0, 1])})

        for raw in inputs[:10]:
            classify(raw)
        times = []
        for raw in inputs:
            start = time.perf_counter()
            classify(raw)
            times.append(1000 * (time.perf_counter() - start))
        reports["tfidf"] = {"n": len(times), "mean_ms": float(np.mean(times)),
                            "p50_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95))}
    write_json(args.output / "summary.json", reports)


if __name__ == "__main__":
    main()
