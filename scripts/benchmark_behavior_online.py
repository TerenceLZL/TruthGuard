"""Measure batch-one latency for the trained neural model."""
import argparse
from pathlib import Path
import subprocess
import sys

from phishing_chain.common import read_json, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n", type=int, default=100)
    args = p.parse_args()
    cfg = read_json(args.root / "protocol.json")["config"]
    args.output.mkdir(parents=True, exist_ok=False)
    result = args.output / "rl.json"
    subprocess.run([sys.executable, str(Path(__file__).with_name("benchmark_online.py")),
                    "--run", str(args.root / f"fold_{args.fold}"), "--dataset", cfg["dataset"],
                    "--data", cfg["data"], "--model", cfg["model"], "--encoder-device", cfg["encoder_device"],
                    "--policy-device", cfg["device"], "--n", str(args.n), "--output", str(result)], check=True)
    write_json(args.output / "summary.json", {"rl": read_json(result)})


if __name__ == "__main__":
    main()
