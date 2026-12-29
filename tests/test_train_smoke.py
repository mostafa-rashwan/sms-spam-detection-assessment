import json
from pathlib import Path

from spamdetect import train
from spamdetect.evaluate import compute_metrics
from spamdetect.predict import SpamClassifier


def test_training_writes_model_metadata_and_reports(trained):
    cfg, metrics, _, _ = trained
    models, reports = Path(cfg["paths"]["models_dir"]), Path(cfg["paths"]["reports_dir"])
    meta = json.loads((models / "metadata.json").read_text(encoding="utf-8"))
    assert (models / "spam_pipeline.joblib").exists()
    assert meta["threshold"] == metrics["threshold"] and meta["data_checksum_sha256"] == "testsum"
    assert (reports / "metrics.json").exists() and (reports / "errors.csv").exists()


def test_threshold_comes_from_training_data_and_respects_the_cap(trained):
    cfg, metrics, _, _ = trained
    assert metrics["threshold"] == metrics["cv"]["pooled"]["threshold"]
    assert metrics["cv"]["pooled"]["ham_fpr"] <= cfg["max_ham_fpr"]


def test_saved_model_reproduces_the_reported_test_metrics(trained):
    cfg, metrics, _, te = trained
    clf = SpamClassifier.load(cfg["paths"]["models_dir"])
    scores = [r["spam_probability"] for r in clf.predict_many(te["text"].tolist())]
    assert compute_metrics(te["label"], scores, clf.threshold) == metrics["test"]


def test_training_is_deterministic(trained, tiny_cfg):
    _, first, tr, te = trained
    again = train.run_training(tiny_cfg, tr, te)
    assert again["threshold"] == first["threshold"] and again["test"] == first["test"]
