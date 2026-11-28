"""Diagnose trained cue selection and compare the two text-MLP training pool sizes."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from phishing_chain.common import read_json, seed_all, write_json
from phishing_chain.data import load_folds, partition, split_report
from phishing_chain.metrics import classification_metrics
from phishing_chain.models import ChainClassifier, DuelingQ, TextClassifier
from phishing_chain.training import Corpus, ChainEnvironment, fit_classifier, predict_text, sequences


@torch.inference_mode()
def diagnose(corpus, f, q, ids, budget=6, cost=.02):
    device = torch.device("cpu")
    rng = np.random.default_rng(13)
    total = {k: 0 for k in ["n", "positive", "zero_cues", "two_or_more_cues", "three_or_more_cues",
                            "has_cues", "stop_at_start_with_cues", "empty_errors", "empty_errors_no_cues",
                            "one_step_can_correct_empty", "rl_corrected_empty", "rl_harmed_empty",
                            "rl_missed_single_step_fix", "total_selected_types"]}
    ys, p_empty, p_rl, p_all = [], [], [], []
    for start in range(0, len(ids), 128):
        batch = ids[start:start + 128]
        env = ChainEnvironment(corpus, f, batch, device, rng, budget=budget, cost=cost)
        initial = env.p.clone()
        correct0 = (initial >= .5) == env.y.bool()
        cues = env.a.sum(1)
        correctable = torch.zeros(len(batch), dtype=torch.bool)
        for k in range(corpus.k):
            ix = torch.where(env.a[:, k])[0]
            if not len(ix):
                continue
            h = f.cell(env.e[ix, k], env.h[ix])
            probability = f.head(torch.cat([env.b[ix], h], 1)).squeeze(-1).sigmoid()
            correctable[ix] |= ((probability >= .5) == env.y[ix].bool()) & ~correct0[ix]
        all_probability = f(env.b, env.e, sequences(env.a, rng, "all")).sigmoid()
        active = torch.ones(len(batch), dtype=torch.bool)
        for step in range(budget):
            actions = q(env.state()).masked_fill(~env.legal(), -torch.inf).argmax(1)
            if step == 0:
                total["stop_at_start_with_cues"] += int(((actions == corpus.k) & (cues > 0)).sum())
            actions[~active] = corpus.k
            _, _, _, done = env.step(actions)
            active &= ~done
            if not active.any():
                break
        correct_rl = (env.p >= .5) == env.y.bool()
        total["n"] += len(batch)
        total["positive"] += int(env.y.sum())
        total["zero_cues"] += int((cues == 0).sum())
        total["has_cues"] += int((cues > 0).sum())
        total["two_or_more_cues"] += int((cues >= 2).sum())
        total["three_or_more_cues"] += int((cues >= 3).sum())
        total["empty_errors"] += int((~correct0).sum())
        total["empty_errors_no_cues"] += int(((~correct0) & (cues == 0)).sum())
        total["one_step_can_correct_empty"] += int(correctable.sum())
        total["rl_corrected_empty"] += int(((~correct0) & correct_rl).sum())
        total["rl_harmed_empty"] += int((correct0 & ~correct_rl).sum())
        total["rl_missed_single_step_fix"] += int((correctable & ~correct_rl).sum())
        total["total_selected_types"] += int(env.length.sum())
        ys.extend(env.y.tolist())
        p_empty.extend(initial.tolist())
        p_rl.extend(env.p.tolist())
        p_all.extend(all_probability.tolist())
    total["stop_at_start_given_cues"] = total["stop_at_start_with_cues"] / max(1, total["has_cues"])
    total["empty_metrics"] = classification_metrics(ys, p_empty)
    total["rl_metrics"] = classification_metrics(ys, p_rl)
    total["all_metrics"] = classification_metrics(ys, p_all)
    total["mean_rl_return"] = 2 * total["rl_metrics"]["accuracy"] - 1 - cost * total["total_selected_types"] / total["n"]
    total["mean_stop_return"] = 2 * total["empty_metrics"]["accuracy"] - 1
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    p.add_argument("--arm", default="grouped_hard_mutation")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    dest = args.root / f"fold_{args.fold}" / args.arm
    result = read_json(dest / "test.json")
    cfg = SimpleNamespace(**result["config"])
    train, test = partition(load_folds(cfg.data, cfg.dataset), args.fold, cfg.seed)
    if split_report(train, test)["split_hash"] != result["split_hash"]:
        raise ValueError("Input fold files changed")
    cache = Path(cfg.cache) if cfg.cache else args.root / "original_cache"
    corpus = Corpus(train + test, cache)
    torch.set_num_threads(cfg.threads)
    f = ChainClassifier(corpus.width).eval()
    q = DuelingQ(corpus.width + f.hidden + 2*corpus.k + 2, corpus.k + 1, dueling=not cfg.no_dueling).eval()
    for m, file in ((f, "classifier.pt"), (q, "q.pt")):
        m.load_state_dict(torch.load(dest / file, map_location="cpu", weights_only=True))
    report = {role: diagnose(corpus, f, q, corpus.ids({role}), cfg.selection_budget, cfg.selection_cost)
              for role in ("rl", "test")}
    seed_all(cfg.seed)
    cfg.device = "cpu"
    model, history = fit_classifier(corpus, TextClassifier(corpus.width), corpus.ids({"detector"}), cfg)
    ids = corpus.ids({"test"})
    report["text_detector_pool"] = {"training": history, "metrics":
        classification_metrics(corpus.labels[ids].numpy(), predict_text(model, corpus, ids, torch.device("cpu")))}
    report["text_outer_pool"] = result["metrics"]["minilm_text"]
    report["single_step_comparison"] = "Label-assisted diagnostic on frozen models"
    write_json(args.output, report)


if __name__ == "__main__":
    main()
