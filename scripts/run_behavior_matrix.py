"""Run the matched-budget comparison for both datasets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from phishing_chain.data import DATASETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/ablation-matrix")
    parser.add_argument("--workers", type=int, default=1)
    args, extra = parser.parse_known_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).with_name("run_behavior_experiment.py")

    def run(dataset):
        subprocess.run([sys.executable, str(script), "--dataset", dataset, "--output",
                        str(root / dataset), *extra], check=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, DATASETS))


if __name__ == "__main__":
    main()
