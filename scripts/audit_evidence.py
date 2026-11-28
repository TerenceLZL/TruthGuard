"""Count cue coverage by role and class for one completed round."""
import argparse
from pathlib import Path
import numpy as np
from phishing_chain.common import read_json, read_jsonl, write_json
from phishing_chain.evidence import VOCAB, VOCAB_HASH


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    config = read_json(args.root / "protocol.json")["config"]
    cache = Path(config["cache"]) if config["cache"] else args.root / "original_cache"
    manifest = read_json(cache / "manifest.json")
    if manifest["vocab_hash"] != VOCAB_HASH:
        raise ValueError("Cue vocabulary differs from current code")
    available = np.load(cache / "available.npy", mmap_mode="r")
    lookup = {key: i for i, key in enumerate(manifest["ids"])}
    rows = read_jsonl(args.root / f"fold_{args.fold}" / "roles.jsonl")
    result = {}
    for role in ("detector", "rl", "test"):
        for label in (0, 1):
            mask = available[[lookup[r["id"]] for r in rows if r["role"] == role and r["label"] == label]]
            result[f"{role}/{label}"] = {"n": len(mask), "zero_cue_fraction": float((~mask.any(1)).mean()),
                "mean_cue_count": float(mask.sum(1).mean()),
                "emails_by_type": {n: int(v) for (n, _, _), v in zip(VOCAB, mask.sum(0))}}
    write_json(args.output, result)


if __name__ == "__main__":
    main()
