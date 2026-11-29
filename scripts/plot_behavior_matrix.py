"""Plot five-fold held-out Macro-F1 and aligned training losses from a completed CV run."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phishing_chain.common import read_json


def save(figure, path):
    figure.tight_layout()
    for ext in ("png", "svg"):
        figure.savefig(path.with_suffix("." + ext), dpi=250)
    plt.close(figure)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path, help="A single dataset's completed run")
    args = p.parse_args()
    summary = read_json(args.root / "summary.json")
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (arm, scores) in enumerate(summary["arms"].items()):
        score = scores["rl"]["macro_f1"]
        ax.errorbar(i, 100 * score["mean"], yerr=100 * score["sample_std"], fmt="o", capsize=4)
    ax.set_xticks(range(len(summary["arms"])))
    ax.set_xticklabels([a.replace("_", "\n") for a in summary["arms"]])
    ax.set_ylabel("Test Macro-F1 (%)")
    ax.set_title(summary["dataset"] + " | five folds, mean ± sample SD")
    save(fig, args.root / "five_fold_macro_f1")
    fig, ax = plt.subplots(figsize=(8, 4))
    for arm in summary["arms"]:
        samples = [read_json(args.root / f"fold_{i}" / arm / "q_training.json")["loss_samples"]
                   for i in range(1, 6)]
        curves = [{p["updates"]: p["loss"] for p in points} for points in samples]
        steps = sorted(set.intersection(*(set(c) for c in curves)))
        if steps:
            values = np.array([[c[t] for t in steps] for c in curves])
            mid, sd = values.mean(0), values.std(0, ddof=1)
            ax.plot(steps, mid, label=arm)
            ax.fill_between(steps, mid-sd, mid+sd, alpha=.15)
    if ax.lines:
        ax.legend()
        ax.set(xlabel="Q optimizer updates", ylabel="Smooth-L1 TD loss")
        save(fig, args.root / "five_fold_q_loss")
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
