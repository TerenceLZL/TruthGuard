"""Check fold membership, single-space edits, actual re-extracted spans and selection scores."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from phishing_chain.behavior_augmentation import canonical_surface, excluded_ranges, TRAIN_OPERATORS
from phishing_chain.common import read_json, read_jsonl, write_jsonl, write_json
from phishing_chain.data import load_folds, partition, split_report
from phishing_chain.evidence import extract, VOCAB


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    settings = read_json(args.root / "protocol.json")["config"]
    folds = load_folds(settings["data"], settings["dataset"])
    cache = Path(settings["cache"]) if settings["cache"] else args.root / "original_cache"
    manifest = read_json(cache / "manifest.json")
    base_ix = {key: i for i, key in enumerate(manifest["ids"])}
    old_b, old_a = [np.load(cache / f"{key}.npy", mmap_mode="r") for key in ("body", "available")]
    reports = []
    for number in range(1, 6):
        folder = args.root / f"fold_{number}"
        train, test = partition(folds, number, settings["seed"])
        if split_report(train, test)["split_hash"] != read_json(folder / "split.json")["split_hash"]:
            raise ValueError("Source folds changed")
        parents = {r["id"]: r for r in train}
        variants = read_jsonl(folder / "candidate_index.jsonl")
        variants_by_id = {r["id"]: r for r in variants}
        vc = folder / "candidate_cache"
        spans = {r["id"]: r["evidence"] for r in read_jsonl(vc / "evidence.jsonl")}
        new_ix = {key: i for i, key in enumerate(read_json(vc / "manifest.json")["ids"])}
        new_b, new_a = [np.load(vc / f"{key}.npy", mmap_mode="r") for key in ("body", "available")]
        counters, review, drift = Counter(), [], []
        for item in variants:
            parent = parents[item["parent_id"]]
            body = parent["body"]
            for field in ("role", "label", "group_id"):
                if parent[field] != item[field]:
                    raise ValueError("Variant escaped its training stratum")
            pos, repl = item["mutation"]["start"], item["mutation"]["replacement"]
            if item["operator"] not in TRAIN_OPERATORS or repl != {"cue_nbsp": "\u00a0", "cue_double_space": "  "}[item["operator"]]:
                raise ValueError("Unexpected training operator")
            changed = body[:pos] + repl + body[pos + 1:]
            if (body[pos] != " " or any(a <= pos < b for a, b in excluded_ranges(body))
                    or canonical_surface(body) != canonical_surface(changed)):
                raise ValueError("Invalid source whitespace edit")
            if not any(n["type_id"] == item["target_type"] and
                       any(s["start"] < pos < s["end"] - 1 for s in n["spans"]) for n in extract(body)):
                raise ValueError("Edit outside its parent cue")
            if extract(changed) != spans[item["id"]]:
                raise ValueError("Candidate evidence does not describe the edited email")
            oi, ni = base_ix[parent["id"]], new_ix[item["id"]]
            drift.append((float(np.dot(old_b[oi], new_b[ni])), int((old_a[oi] & ~new_a[ni]).sum()),
                          int((~old_a[oi] & new_a[ni]).sum())))
            counters[item["role"]] += 1
            if counters[item["role"]] <= 12:
                review.append({"parent_id": parent["id"], "role": item["role"], "target": VOCAB[item["target_type"]][0],
                               "original_body": body, "variant_body": changed, "reviewer": "", "status": "UNREVIEWED"})
        for arm in settings["arms"]:
            seen = set()
            for r in read_jsonl(folder / arm / "selection.jsonl"):
                v = variants_by_id[r["id"]]
                if (v["id"] in seen or any(v[k] != r[k] for k in ("role", "label", "parent_id", "reference_bce"))):
                    raise ValueError("Invalid selection record")
                seen.add(v["id"])
        reports.append({"fold": number, "candidate_counts": dict(counters), "embedding_and_cue_drift":
                        dict(zip(("mean_body_cosine", "mean_lost_types", "mean_gained_types"),
                                 np.mean(drift, axis=0).tolist())) if drift else None})
        write_jsonl(args.output / f"fold_{number}_manual_review.jsonl", review)
    write_json(args.output / "audit.json", {"folds": reports})


if __name__ == "__main__":
    main()
