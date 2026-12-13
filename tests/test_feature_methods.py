"""The three feature extraction methods (binary, count, TF-IDF) and the selector."""

import copy

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from spamdetect.features import (
    FEATURE_METHODS,
    TOKEN_PATTERN,
    build_binary,
    build_count,
    build_features,
    build_tfidf,
    feature_extraction,
)
from spamdetect.models import make_grid, make_pipeline
from spamdetect.preprocessing import Preprocessor

TRAIN = ["free free prize now", "see you at lunch", "free prize win win win", "lunch at six"]


def test_binary_returns_only_zeros_and_ones(tiny_cfg):
    vec = build_binary(tiny_cfg).fit(TRAIN)
    x = vec.transform(TRAIN + ["win win win win free"]).toarray()
    assert set(np.unique(x)) == {0, 1}
    assert x[-1, vec.vocabulary_["win"]] == 1  # repeated 4 times, still 1


def test_count_counts_word_occurrences(tiny_cfg):
    vec = build_count(tiny_cfg).fit(TRAIN)
    x = vec.transform(["win win win free prize, FREE!"])
    assert x[0, vec.vocabulary_["win"]] == 3
    assert x[0, vec.vocabulary_["free"]] == 2  # lower-cased by the project's preprocess
    assert x[0, vec.vocabulary_["win win"]] == 2  # bigrams counted too
    assert x[0, vec.vocabulary_["lunch"]] == 0


def test_tfidf_weights_match_the_formula(tiny_cfg):
    vec = build_tfidf(tiny_cfg).fit(TRAIN)
    msg = "free free prize lunch"
    got = vec.transform([msg]).toarray()[0]
    n, vocab = len(TRAIN), vec.vocabulary_
    analyse = vec.build_analyzer()
    docs = [set(analyse(t)) for t in TRAIN]
    tf: dict[str, int] = {}
    for term in analyse(msg):
        if term in vocab:
            tf[term] = tf.get(term, 0) + 1
    expected = np.zeros(len(vocab))
    for term, c in tf.items():
        df = sum(term in d for d in docs)
        idf = np.log((1 + n) / (1 + df)) + 1  # smooth_idf
        expected[vocab[term]] = (1 + np.log(c)) * idf  # sublinear_tf
    expected /= np.linalg.norm(expected)  # L2 norm
    np.testing.assert_allclose(got, expected)
    # "free" and "prize" are equally rare in training, so the higher count makes "free" weigh more
    assert got[vocab["free"]] > got[vocab["prize"]]


@pytest.mark.parametrize("method", FEATURE_METHODS)
def test_all_methods_share_word_columns(tiny_cfg, method):
    ref = build_count(tiny_cfg).fit(TRAIN).vocabulary_
    feats = feature_extraction(method, tiny_cfg).fit(TRAIN)
    assert feats.transformer_list[0][1].vocabulary_ == ref
    assert [name for name, _ in feats.transformer_list] == ["word", "char"]


@pytest.mark.parametrize("method", FEATURE_METHODS)
def test_fit_on_train_only(tiny_cfg, method):
    feats = feature_extraction(method, tiny_cfg).fit(TRAIN)
    names = feats.get_feature_names_out()
    assert not any("zzyzx" in n for n in names)
    assert feats.transform(["zzyzx only in test"]).shape[1] == len(names)


@pytest.mark.parametrize("method", FEATURE_METHODS)
def test_preprocessing_applied_once_inside_vectoriser(tiny_cfg, method):
    feats = feature_extraction(method, tiny_cfg)
    word = feats.transformer_list[0][1]
    assert isinstance(word.preprocessor, Preprocessor)
    word.fit(["Call 09061701461 to WIN £150"])
    assert {"phonetoken", "currencytoken", "win"} <= set(word.vocabulary_)


def test_unknown_method_rejected(tiny_cfg):
    with pytest.raises(ValueError, match="Unknown feature method"):
        feature_extraction("word2vec", tiny_cfg)


def test_default_pipeline_is_unchanged_tfidf(tiny_cfg):
    """The training pipeline still uses the previous word + char TF-IDF union, value for value."""
    pre = Preprocessor(**tiny_cfg["preprocess"])
    old = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                 preprocessor=pre, token_pattern=TOKEN_PATTERN)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True,
                                 min_df=2, preprocessor=pre)),
    ]).fit(TRAIN)
    no_key = copy.deepcopy(tiny_cfg)
    no_key["features"].pop("method", None)
    explicit = copy.deepcopy(tiny_cfg)
    explicit["features"]["method"] = "tfidf"
    for cfg in (no_key, explicit):
        new = build_features(cfg).fit(TRAIN)
        assert list(new.get_feature_names_out()) == list(old.get_feature_names_out())
        np.testing.assert_array_equal(new.transform(TRAIN).toarray(), old.transform(TRAIN).toarray())


@pytest.mark.parametrize("method", FEATURE_METHODS)
def test_each_method_runs_in_the_model_pipeline(tiny_cfg, raw_df, method):
    cfg = copy.deepcopy(tiny_cfg)
    cfg["features"]["method"] = method
    grid = make_grid("linear_svm", cfg)
    params = {k: v[0] for k, v in grid.items()}  # features__word__min_df still valid
    pipe = make_pipeline("linear_svm", cfg, params)
    y = (raw_df["label"] == "spam").astype(int).to_numpy()
    pipe.fit(raw_df["text"].to_numpy(), y)
    proba = pipe.predict_proba(raw_df["text"].to_numpy())[:, 1]
    assert proba.shape == (len(y),) and ((proba >= 0) & (proba <= 1)).all()
