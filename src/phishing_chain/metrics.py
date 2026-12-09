import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def classification_metrics(y, probability, threshold=0.5):
    y, p = np.asarray(y), np.asarray(probability)
    if len(y) != len(p) or not len(y) or not np.isfinite(p).all():
        raise ValueError("Invalid prediction arrays")
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "threshold": threshold, "accuracy": float(accuracy_score(y, pred)),
            "macro_precision": float(precision_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
            "macro_recall": float(recall_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
            "phishing_precision": float(precision_score(y, pred, zero_division=0)),
            "phishing_recall": float(recall_score(y, pred, zero_division=0)),
            "phishing_f1": float(f1_score(y, pred, average="binary", pos_label=1, zero_division=0)),
            "fpr": float(fp / (fp + tn)) if fp + tn else None,
            "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else None,
            "pr_auc_ap": float(average_precision_score(y, p)) if len(set(y)) == 2 else None,
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def summarize_folds(folds):
    if len(folds) != 5:
        raise ValueError("Five held-out fold results are required")
    summary = {}
    for method, first in folds[0].items():
        summary[method] = {}
        for metric, value in first.items():
            if isinstance(value, str) or metric == "threshold":
                continue
            values = [fold[method][metric] for fold in folds]
            complete = all(v is not None for v in values)
            summary[method][metric] = {"fold_values": values,
                "mean": float(np.mean(values)) if complete else None,
                "sample_std": float(np.std(values, ddof=1)) if complete else None}
    return summary
