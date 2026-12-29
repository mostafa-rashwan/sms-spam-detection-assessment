"""Compare BOW and TF-IDF features: same data, same models, accuracy, spam metrics, confusion matrix."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from .evaluate import compute_metrics
from .features import build_count, build_tfidf
from .models import make_estimator

EXAMPLE = "Free prize! Call now to claim your free prize"
FEATURES = {"BOW": build_count, "TF-IDF": build_tfidf}
MODELS = {"Naive Bayes": "multinomial_nb", "Linear SVM": "linear_svm"}


def example_table(cfg: dict[str, Any], texts, message: str = EXAMPLE) -> pd.DataFrame:
    """BOW count and TF-IDF weight of every single word of ``message``."""
    bow, tfidf = build_count(cfg).fit(texts), build_tfidf(cfg).fit(texts)
    counts, weights = bow.transform([message]), tfidf.transform([message])
    rows = [{"word": w, "BOW": int(counts[0, bow.vocabulary_[w]]),
             "TF-IDF": round(float(weights[0, tfidf.vocabulary_[w]]), 3)}
            for w in bow.get_feature_names_out()[counts.nonzero()[1]] if " " not in w]
    return pd.DataFrame(rows).sort_values("TF-IDF", ascending=False, ignore_index=True)


def compare_features(cfg: dict[str, Any], train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """Train every model on BOW and on TF-IDF, then score it on the test split."""
    rows = []
    for feature_name, build in FEATURES.items():
        for model_name, key in MODELS.items():
            pipe = Pipeline([("features", build(cfg)), ("clf", make_estimator(key, cfg["seed"]))])
            pipe.fit(train_df["text"], train_df["label"])
            m = compute_metrics(test_df["label"], pipe.predict_proba(test_df["text"])[:, 1], 0.5)
            rows.append({"features": feature_name, "model": model_name,
                         **{k: round(m[k], 4) for k in ("accuracy", "precision", "recall", "f1")},
                         **{k.upper(): m[k] for k in ("tn", "fp", "fn", "tp")}})
    return pd.DataFrame(rows)


def main() -> None:
    """CLI: ``python -m spamdetect.compare --config config.yaml``."""
    from .config import load_config
    from .data import prepare_data

    ap = argparse.ArgumentParser(description="Compare BOW and TF-IDF features")
    ap.add_argument("--config", default="config.yaml")
    cfg = load_config(ap.parse_args().config)
    train_df, test_df, _ = prepare_data(cfg)
    example = example_table(cfg, train_df["text"])
    results = compare_features(cfg, train_df, test_df)

    reports = Path(cfg["paths"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    example.to_csv(reports / "feature_example.csv", index=False)
    results.to_csv(reports / "bow_vs_tfidf.csv", index=False)
    print(f"\n1) One message as numbers: {EXAMPLE!r}\n")
    print(example.to_string(index=False))
    print(f"\n2) BOW vs TF-IDF on {len(test_df)} test messages\n")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
