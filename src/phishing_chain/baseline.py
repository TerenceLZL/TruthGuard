from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .common import write_json, write_jsonl
from .metrics import classification_metrics


def run_tfidf_cv(args):
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from .data import load_folds, partition
    from .metrics import summarize_folds

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    folds = load_folds(args.data, args.dataset)
    results = []
    for number in range(1, 6):
        train, test = partition(folds, number, args.seed)
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=.995,
                                      max_features=100000, sublinear_tf=True, dtype=np.float32)),
            ("lr", LogisticRegression(solver="liblinear", max_iter=1000, random_state=args.seed))])
        search = GridSearchCV(pipeline, {"lr__C": [.1, 1., 10.]}, scoring="f1_macro",
                              cv=StratifiedKFold(3, shuffle=True, random_state=args.seed))
        search.fit([r["body"] for r in train], [r["label"] for r in train])
        p = search.predict_proba([r["body"] for r in test])[:, 1]
        metrics = classification_metrics([r["label"] for r in test], p)
        dest = out / f"fold_{number}"
        dest.mkdir()
        joblib.dump(search.best_estimator_, dest / "model.joblib")
        write_json(dest / "test.json", {"metrics": metrics, "C": search.best_params_["lr__C"],
                                        "n_train": len(train), "held_out_fold": number})
        write_jsonl(dest / "test_predictions.jsonl", [{"id": r["id"], "group_id": r["group_id"],
                    "label": r["label"], "probabilities": {"tfidf": float(value)}} for r, value in zip(test, p)])
        results.append({"tfidf": metrics})
    report = summarize_folds(results)
    write_json(out / "summary.json", report)
    return report
