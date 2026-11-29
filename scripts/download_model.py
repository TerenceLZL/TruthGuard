"""Download the public encoder at the revision recorded with the experiment assets."""
import argparse
from pathlib import Path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REFERENCE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REFERENCE_REVISION)
    parser.add_argument("--output", default="models/all-MiniLM-L6-v2")
    args = parser.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    revision = HfApi().model_info(MODEL_ID, revision=args.revision).sha
    folder = Path(args.output)
    snapshot_download(MODEL_ID, revision=revision, local_dir=folder,
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                                      "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"])
    (folder / "REVISION.txt").write_text(revision + "\n", encoding="utf-8")
    print(MODEL_ID, revision, folder, flush=True)


if __name__ == "__main__":
    main()
