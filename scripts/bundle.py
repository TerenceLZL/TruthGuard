"""Create a portable archive without macOS resource forks or local environments."""
import argparse
import tarfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("output")
p.add_argument("--assets", action="store_true")
args = p.parse_args()
roots = [Path(x) for x in ["src", "tests", "scripts", "pyproject.toml", "README.md"]]
if args.assets:
    roots += [Path("vendor/wheels"), Path("models/all-MiniLM-L6-v2")]
with tarfile.open(args.output, "w:gz", format=tarfile.PAX_FORMAT) as archive:
    for root in roots:
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        for file in files:
            if file.is_symlink() or not file.is_file():
                continue
            if any(x.startswith(".") or x == "__pycache__" or x.endswith(".egg-info") for x in file.parts):
                continue
            archive.add(file, arcname=str(file), recursive=False)
print(args.output)
