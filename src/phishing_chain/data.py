"""Read the five supplied folds verbatim and assign training roles within a round."""
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .common import digest, read_json

DATASETS = ("Enron-Phishing_Pot", "Kaggle-PED")
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data"
LABELS = {"legitimate": 0, "benign": 0, "normal": 0, "phishing": 1, 0: 0, 1: 1}


def load_folds(root, dataset):
    folds = []
    for fold in range(1, 6):
        path = Path(root) / dataset / f"{dataset}_fold_{fold}.json"
        records = read_json(path)
        if not isinstance(records, list) or not records:
            raise ValueError(f"{path} must contain a nonempty JSON array")
        rows = []
        for line, item in enumerate(records, 1):
            if not isinstance(item, dict) or not isinstance(item.get("body"), str) or item.get("label") not in LABELS:
                raise ValueError(f"Invalid body or label in {path}, record {line}")
            body_hash = digest(item["body"])
            rows.append({**item, "id": f"{dataset}:fold{fold}:{line}", "dataset": dataset,
                         "label": LABELS[item["label"]], "fold": fold, "group_id": body_hash,
                         "body_hash": body_hash})
        folds.append(rows)
    return folds


def partition(folds, held_out, seed):
    if len(folds) != 5 or held_out not in range(1, 6):
        raise ValueError("Expected five supplied folds and a held-out fold from 1 to 5")
    train = [r for i, rows in enumerate(folds, 1) if i != held_out for r in rows]
    _, policy = train_test_split(np.arange(len(train)), test_size=.25, random_state=seed,
                                 stratify=[r["label"] for r in train])
    policy = set(policy.tolist())
    assigned = [dict(r, role="rl" if i in policy else "detector") for i, r in enumerate(train)]
    test = [dict(r, role="test") for r in folds[held_out - 1]]
    return assigned, test


def split_report(train, test):
    pools = {name: [r for r in train if r["role"] == name] for name in ("detector", "rl")}
    pools["test"] = test
    hashes = {name: {r["body_hash"] for r in rows} for name, rows in pools.items()}
    return {"counts": {k: len(v) for k, v in pools.items()},
            "class_counts": {k: dict(Counter(r["label"] for r in v)) for k, v in pools.items()},
            "shared_exact_bodies": {f"{a}/{b}": len(hashes[a] & hashes[b])
                                    for a, b in (("detector", "rl"), ("detector", "test"), ("rl", "test"))},
            "split_hash": digest("\n".join(f"{r['id']}|{r['body_hash']}|{r['label']}|{r['role']}"
                                           for rows in pools.values() for r in rows))}
