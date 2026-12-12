import numpy as np

from spamdetect import data
from spamdetect.compare import compare_features, example_table
from spamdetect.evaluate import compute_metrics
from spamdetect.features import build_bow, build_word_tfidf


def test_bow_counts_words_and_shares_columns_with_tfidf(tiny_cfg):
    texts = ["the red dog dog", "cat eats dog"]
    bow, tfidf = build_bow(tiny_cfg).fit(texts), build_word_tfidf(tiny_cfg).fit(texts)
    assert bow.transform(texts)[0, bow.vocabulary_["dog"]] == 2
    assert bow.vocabulary_ == tfidf.vocabulary_


def test_example_table(tiny_cfg):
    table = example_table(tiny_cfg, ["free prize now", "see you now"], "free free now").set_index("word")
    assert table.loc["free", "BOW"] == 2
    assert table.loc["free", "TF-IDF"] > table.loc["now", "TF-IDF"]


def test_compare_features(tiny_cfg, raw_df):
    df, _ = data.clean(raw_df)
    train_df, test_df = data.split(df, tiny_cfg["test_size"], tiny_cfg["seed"])
    out = compare_features(tiny_cfg, train_df, test_df)
    assert len(out) == 4 and set(out["features"]) == {"BOW", "TF-IDF"}
    assert (out[["TN", "FP", "FN", "TP"]].sum(axis=1) == len(test_df)).all()
    assert np.allclose((out["TN"] + out["TP"]) / len(test_df), out["accuracy"], atol=1e-4)


def test_accuracy_matches_confusion_counts():
    m = compute_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.9, 0.8, 0.7]), 0.5)
    assert m["accuracy"] == 0.75 == (m["tp"] + m["tn"]) / 4
