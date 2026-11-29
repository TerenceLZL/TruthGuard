import argparse
import json

from .behavior_augmentation import ARMS
from .data import DATASETS, DEFAULT_ROOT, load_folds, partition, split_report


def parser():
    p = argparse.ArgumentParser(description="TruthGuard five-fold phishing email detection")
    sub = p.add_subparsers(dest="command", required=True)

    def dataset_args(a):
        a.add_argument("--data", "--data-root", default=str(DEFAULT_ROOT), help="Parent of the dataset directories")
        a.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
        a.add_argument("--seed", type=int, default=42)

    def encoder_args(a, standalone=False):
        a.add_argument("--model", default="models/all-MiniLM-L6-v2")
        device = ("--encoder-device", "--device") if standalone else ("--encoder-device",)
        batch = ("--encode-batch-size", "--batch-size") if standalone else ("--encode-batch-size",)
        a.add_argument(*device, default="cpu")
        a.add_argument(*batch, type=int, default=64)

    a = sub.add_parser("cv", aliases=["neural"], help="Train and evaluate all five supplied folds")
    dataset_args(a)
    encoder_args(a)
    a.add_argument("--output", help="Fresh output directory (default runs/<dataset>)")
    a.add_argument("--cache", help="Optional original feature cache created with encode")
    a.add_argument("--device", default="cpu", help="Device for GRU, text MLP and Q training")
    a.add_argument("--threads", type=int, default=2)
    a.add_argument("--epochs", type=int, default=8)
    a.add_argument("--transitions", type=int, default=100000)
    a.add_argument("--batch-size", type=int, default=64)
    a.add_argument("--q-lr", type=float, default=1e-3)
    a.add_argument("--selection-cost", type=float, default=.02)
    a.add_argument("--selection-budget", type=int, default=6)
    a.add_argument("--exploration-transitions", type=int, default=60000)
    a.add_argument("--target-sync-updates", type=int, default=1000)
    a.add_argument("--progress-interval", type=int, default=0)
    a.add_argument("--no-dueling", action="store_true")
    a.add_argument("--no-double", action="store_true")
    a.add_argument("--arms", nargs="+", choices=ARMS, default=["grouped_hard_mutation"])

    a = sub.add_parser("encode", help="Cache the frozen original features")
    dataset_args(a)
    encoder_args(a, standalone=True)
    a.add_argument("--output")
    a.add_argument("--limit", type=int, default=0, help="Partial caches are for testing only")

    a = sub.add_parser("check-folds", help="Check fold counts, role assignments and exact body overlap")
    dataset_args(a)
    a = sub.add_parser("tfidf", help="Five-fold TF-IDF logistic-regression baseline")
    dataset_args(a)
    a.add_argument("--output", required=True)
    a = sub.add_parser("annotate", help="Export blind manual annotation forms for a round")
    dataset_args(a)
    a.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    a.add_argument("--output", default="data/annotation-v1")
    a = sub.add_parser("doctor")
    a.add_argument("--device", default="cpu")
    a.add_argument("--output", default="runs/doctor.json")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command in {"cv", "neural"}:
        from .cross_validation import run
        from .training import policy_settings
        if min(args.epochs, args.batch_size, args.encode_batch_size, args.threads) < 1:
            raise ValueError("Training epochs, batch sizes and thread count must be positive")
        if len(set(args.arms)) != len(args.arms):
            raise ValueError("Duplicate augmentation condition")
        policy_settings(args)
        args.output = args.output or f"runs/{args.dataset}"
        result = run(args)
    elif args.command == "check-folds":
        folds = load_folds(args.data, args.dataset)
        result = {i: split_report(*partition(folds, i, args.seed)) for i in range(1, 6)}
    elif args.command == "tfidf":
        from .baseline import run_tfidf_cv
        result = run_tfidf_cv(args)
    elif args.command == "doctor":
        from .doctor import doctor
        result = doctor(args.device, args.output)
    elif args.command == "encode":
        from .encoding import encode_corpus
        args.output = args.output or f"cache/{args.dataset}-minilm"
        result = encode_corpus(args)
    elif args.command == "annotate":
        from .evidence import annotation_forms
        result = annotation_forms(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
