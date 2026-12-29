import numpy as np

from spamdetect.compare import compare_features, example_table
from spamdetect.features import build_count, build_tfidf


def test_bow_counts_words_and_shares_columns_with_tfidf(tiny_cfg):
    texts = ["the red dog dog", "cat eats dog"]
    bow, tfidf = build_count(tiny_cfg).fit(texts), build_tfidf(tiny_cfg).fit(texts)
    assert bow.transform(texts)[0, bow.vocabulary_["dog"]] == 2
    assert bow.vocabulary_ == tfidf.vocabulary_


def test_example_table(tiny_cfg):
    table = example_table(tiny_cfg, ["free prize now", "see you now"], "free free now").set_index("word")
    assert table.loc["free", "BOW"] == 2
    assert table.loc["free", "TF-IDF"] > table.loc["now", "TF-IDF"]


def test_compare_features(tiny_cfg, split_frames):
    train_df, test_df = split_frames
    out = compare_features(tiny_cfg, train_df, test_df)
    assert len(out) == 4 and set(out["features"]) == {"BOW", "TF-IDF"}
    assert (out[["TN", "FP", "FN", "TP"]].sum(axis=1) == len(test_df)).all()
    assert np.allclose((out["TN"] + out["TP"]) / len(test_df), out["accuracy"], atol=1e-4)
