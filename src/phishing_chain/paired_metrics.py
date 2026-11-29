"""Paired held-out predictions and duplicate-group bootstrap estimates."""
import numpy as np

from .metrics import classification_metrics


def convert(rows, policy="rl", parent=False):
    return [{"id": row["parent_id"] if parent else row["id"], "group_id": row["group_id"],
             "label": row["label"], "probability": row["probabilities"][policy]} for row in rows]


def _macro_f1(counts):
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    positive = 2 * tp + fp + fn
    negative = 2 * tn + fp + fn
    return 0.5 * (np.divide(2 * tp, positive, out=np.zeros_like(tp, dtype=float), where=positive > 0)
                  + np.divide(2 * tn, negative, out=np.zeros_like(tn, dtype=float), where=negative > 0))


def paired(a, b, seed=2718):
    if not a or len(a) != len(b) or any(
            (x["id"], x["label"], x["group_id"]) != (y["id"], y["label"], y["group_id"])
            for x, y in zip(a, b)):
        raise ValueError("Paired predictions must cover the same emails, labels and groups")
    groups = sorted({row["group_id"] for row in a})
    lookup = {group: i for i, group in enumerate(groups)}
    counts = np.zeros((2, len(groups), 4), dtype=int)
    for i, rows in enumerate((a, b)):
        for row in rows:
            cell = 2 * row["label"] + int(row["probability"] >= .5)
            counts[i, lookup[row["group_id"]], cell] += 1

    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(20):
        weights = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), size=100)
        scores = _macro_f1(np.einsum("bg,mgk->mbk", weights, counts))
        deltas.extend(scores[1] - scores[0])
    labels = np.array([row["label"] for row in a])
    left = np.array([row["probability"] for row in a])
    right = np.array([row["probability"] for row in b])
    correct_left = (left >= .5) == labels
    correct_right = (right >= .5) == labels
    left_f1, right_f1 = _macro_f1(counts.sum(axis=1))
    return {"n": len(a), "groups": len(groups), "a": classification_metrics(labels, left),
            "b": classification_metrics(labels, right), "macro_f1_delta_b_minus_a": float(right_f1 - left_f1),
            "descriptive_group_bootstrap_95": np.quantile(deltas, [.025, .975]).tolist(),
            "corrected": int((~correct_left & correct_right).sum()),
            "introduced": int((correct_left & ~correct_right).sum())}
