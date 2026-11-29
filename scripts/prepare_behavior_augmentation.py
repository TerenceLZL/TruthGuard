"""Reconstruct either training pool's candidate JSONL from the completed fold index."""
import argparse
from pathlib import Path

from phishing_chain.common import read_json, read_jsonl, write_jsonl, digest
from phishing_chain.data import load_folds, partition, split_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    folder = args.root / f"fold_{args.fold}"
    cfg = read_json(args.root / "protocol.json")["config"]
    train, test = partition(load_folds(cfg["data"], cfg["dataset"]), args.fold, cfg["seed"])
    if split_report(train, test)["split_hash"] != read_json(folder / "split.json")["split_hash"]:
        raise ValueError("Input fold files changed")
    parents = {r["id"]: r for r in train}
    records = read_jsonl(folder / "candidate_index.jsonl")
    for role in ("detector", "rl"):
        def materialize():
            for candidate in records:
                if candidate["role"] != role:
                    continue
                parent = parents[candidate["parent_id"]]
                start = candidate["mutation"]["start"]
                body = parent["body"][:start] + candidate["mutation"]["replacement"] + parent["body"][start + 1:]
                yield {**parent, **candidate, "body": body, "body_hash": digest(body)}
        write_jsonl(args.output / (role + ".jsonl"), materialize())


if __name__ == "__main__":
    main()
