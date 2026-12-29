import json
import shutil
import sys
import warnings

import pytest

from spamdetect.predict import SpamClassifier, main


def _clf(cfg):
    return SpamClassifier.load(cfg["paths"]["models_dir"])


def test_schema_and_obvious_examples(trained):
    clf = _clf(trained[0])
    spam = clf.predict("WINNER!! Claim your £1000 prize, call 09061701461 now")
    ham = clf.predict("Ok see you at the station, bring the umbrella")
    assert set(spam) == {"label", "spam_probability", "threshold"}
    assert spam["label"] == "spam" and ham["label"] == "ham"
    assert 0 <= ham["spam_probability"] < spam["spam_probability"] <= 1
    assert len(clf.predict_many(["hello there", "free prize now"])) == 2


def test_label_follows_the_saved_threshold(trained):
    clf = _clf(trained[0])
    message = "Claim your prize now"
    score = clf.predict(message)["spam_probability"]
    clf.threshold = score
    assert clf.predict(message)["label"] == "spam"
    clf.threshold = score + 0.001
    assert clf.predict(message)["label"] == "ham"


@pytest.mark.parametrize("bad", ["", "   ", None, 42, "x" * 5000])
def test_invalid_inputs_raise(trained, bad):
    with pytest.raises(ValueError):
        _clf(trained[0]).predict(bad)


def test_missing_model_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train first"):
        SpamClassifier.load(tmp_path)


def test_version_mismatch_warns(trained, tmp_path):
    models = shutil.copytree(trained[0]["paths"]["models_dir"], tmp_path / "models")
    meta = json.loads((models / "metadata.json").read_text())
    meta["sklearn_version"] = "0.0.1"
    (models / "metadata.json").write_text(json.dumps(meta))
    with pytest.warns(RuntimeWarning, match="scikit-learn"):
        SpamClassifier.load(models)


def test_no_warning_when_versions_match(trained):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _clf(trained[0])


def test_explain_returns_ngrams(trained):
    clf = _clf(trained[0])
    top = clf.explain("WINNER!! Claim your £1000 prize now", top_k=3)
    assert 0 < len(top) <= 3 and all(isinstance(n, str) for n, _ in top)


def run_cli(monkeypatch, capfdbinary, *args):
    monkeypatch.setattr(sys, "argv", ["predict", *map(str, args)])
    with pytest.raises(SystemExit) as stop:
        main()
    sys.stdout.flush()
    out, err = capfdbinary.readouterr()
    return stop.value.code, [json.loads(x) for x in out.decode("utf-8").splitlines()], err.decode()


def test_cli_scores_good_rows_and_reports_bad_ones(trained, tmp_path, monkeypatch, capfdbinary):
    csv = tmp_path / "in.csv"
    csv.write_text('text\nN/A\n""\nFree prize 😀 call 09061701461\n', encoding="utf-8")
    code, rows, _ = run_cli(monkeypatch, capfdbinary, "--file", csv,
                            "--model-dir", trained[0]["paths"]["models_dir"])
    assert code == 1
    assert [r["text"] for r in rows] == ["N/A", "", "Free prize 😀 call 09061701461"]
    assert ["error" in r for r in rows] == [False, True, False]


def test_cli_refuses_a_file_without_a_header(trained, tmp_path, monkeypatch, capfdbinary):
    csv = tmp_path / "in.csv"
    csv.write_text("Free prize\nsee you at 6\n", encoding="utf-8")
    code, rows, err = run_cli(monkeypatch, capfdbinary, "--file", csv,
                              "--model-dir", trained[0]["paths"]["models_dir"])
    assert code == 1 and rows == [] and "'text' column" in err
