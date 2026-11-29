"""Recompute five-fold statistics from completed held-out predictions and fold reports."""
import argparse
from pathlib import Path
import numpy as np

from phishing_chain.common import read_json, read_jsonl, write_json
from phishing_chain.metrics import classification_metrics, summarize_folds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    args = p.parse_args()
    cfg = read_json(args.root / "protocol.json")["config"]
    summaries = {}
    for arm in cfg["arms"]:
        tables, seen = [], set()
        for number in range(1, 6):
            fold = args.root / f"fold_{number}"
            out = fold / arm
            table = read_json(out / "test.json")["metrics"]
            predictions = read_jsonl(out / "test_predictions.jsonl")
            ids = {r["id"] for r in predictions}
            roles = {r["id"]: r for r in read_jsonl(fold / "roles.jsonl") if r["role"] == "test"}
            if (ids != set(roles) or seen & ids or len(ids) != len(predictions)
                    or any(r["fold"] != number or r["label"] != roles[r["id"]]["label"] for r in predictions)):
                raise ValueError("Held-out prediction identities, labels or fold coverage mismatch")
            seen.update(ids)
            for name in table:
                metrics = classification_metrics([r["label"] for r in predictions],
                                                 [r["probabilities"][name] for r in predictions])
                for key, value in metrics.items():
                    if key in ("macro_precision", "macro_recall", "phishing_f1") and key not in table[name]:
                        # Older fold reports can be completed from their held-out predictions.
                        table[name][key] = value
                        continue
                    saved = table[name][key]
                    if (value is None) != (saved is None) or (value is not None and not np.isclose(value, saved)):
                        raise ValueError(f"Fold {number}/{arm}/{name} inconsistent {key}")
            tables.append(table)
        summaries[arm] = summarize_folds(tables)
    write_json(args.root / "summary.json", {"dataset": cfg["dataset"], "folds": 5, "sd_ddof": 1, "arms": summaries})


if __name__ == "__main__":
    main()
