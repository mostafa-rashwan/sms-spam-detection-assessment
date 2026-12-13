"""Feature extraction transformers. Everything is fitted inside ``Pipeline.fit``."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

from .preprocessing import PLACEHOLDERS, Preprocessor, preprocess

TOKEN_PATTERN = r"(?u)\b\w+\b"
META_NAMES = ["n_chars", "digit_ratio", "upper_ratio", "n_exclaim", *[f"n_{p}" for p in PLACEHOLDERS]]


class MetaFeatures(BaseEstimator, TransformerMixin):
    """Simple stylistic / count features computed from the raw text."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        rows = []
        for t in X:
            n = max(len(t), 1)
            tokens = preprocess(t).split()
            rows.append([
                len(t),
                sum(c.isdigit() for c in t) / n,
                sum(c.isupper() for c in t) / n,
                t.count("!"),
                *[tokens.count(p) for p in PLACEHOLDERS],
            ])
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(META_NAMES, dtype=object)


# --------------------------------------------------------------------------------------------
# Feature extraction: three methods, one function each, plus ``feature_extraction`` to pick one.
# Every vectoriser gets the project's single ``Preprocessor`` (so text is cleaned exactly once,
# inside the vectoriser) and the same word n-gram range / token pattern. Nothing is fitted here:
# fitting happens in ``Pipeline.fit`` on the training split only, so there is no data leakage.
# --------------------------------------------------------------------------------------------

FEATURE_METHODS = ("binary", "count", "tfidf")
DEFAULT_METHOD = "tfidf"  # the method the project already used; see ``features.method`` in config.yaml


def build_binary(cfg: dict[str, Any], min_df: int = 1) -> CountVectorizer:
    """Binary representation: one column per word (or word pair), 1 if it occurs in the message, else 0."""
    return CountVectorizer(
        binary=True, ngram_range=tuple(cfg["features"]["word_ngram"]), min_df=min_df,
        preprocessor=Preprocessor(**cfg["preprocess"]), token_pattern=TOKEN_PATTERN)


def build_count(cfg: dict[str, Any], min_df: int = 1) -> CountVectorizer:
    """Count vectorisation (Bag of Words): one column per word (or word pair), each cell is a count."""
    return CountVectorizer(
        binary=False, ngram_range=tuple(cfg["features"]["word_ngram"]), min_df=min_df,
        preprocessor=Preprocessor(**cfg["preprocess"]), token_pattern=TOKEN_PATTERN)


build_bow = build_count  # earlier name, still used by ``compare``


def build_tfidf(cfg: dict[str, Any], min_df: int = 1) -> TfidfVectorizer:
    """TF-IDF on words: the same columns as ``build_count``, each cell is a weight.

    Weight = (1 + log tf) in the message x idf (rarer across training messages = higher),
    then each message vector is L2-normalised (scikit-learn defaults, ``sublinear_tf=True``).
    """
    return TfidfVectorizer(
        ngram_range=tuple(cfg["features"]["word_ngram"]), sublinear_tf=True, min_df=min_df,
        preprocessor=Preprocessor(**cfg["preprocess"]), token_pattern=TOKEN_PATTERN)


build_word_tfidf = build_tfidf  # earlier name, still used by ``compare``


WORD_BUILDERS = {"binary": build_binary, "count": build_count, "tfidf": build_tfidf}


def build_char(method: str, cfg: dict[str, Any]) -> CountVectorizer:
    """Character n-grams (``char_wb``) in the same representation as ``method``.

    For ``tfidf`` this is exactly the character TF-IDF the project already used.
    """
    kwargs: dict[str, Any] = dict(analyzer="char_wb", ngram_range=tuple(cfg["features"]["char_ngram"]),
                                  min_df=2, preprocessor=Preprocessor(**cfg["preprocess"]))
    if method == "tfidf":
        return TfidfVectorizer(sublinear_tf=True, **kwargs)
    return CountVectorizer(binary=(method == "binary"), **kwargs)


def feature_extraction(method: str, cfg: dict[str, Any], min_df: int = 1) -> FeatureUnion:
    """Return the unfitted feature step for ``method`` ("binary", "count" or "tfidf").

    Word n-grams always; character n-grams if ``features.use_char``; meta features if
    ``features.use_meta``. The parts keep the names ``word`` / ``char`` / ``meta`` so the
    existing tuning grid (``features__word__min_df``) works with every method.
    """
    if method not in WORD_BUILDERS:
        raise ValueError(f"Unknown feature method {method!r}; choose one of {FEATURE_METHODS}")
    f = cfg["features"]
    parts: list[tuple[str, Any]] = [("word", WORD_BUILDERS[method](cfg, min_df))]
    if f.get("use_char", True):
        parts.append(("char", build_char(method, cfg)))
    if f.get("use_meta", False):
        parts.append(("meta", Pipeline([("m", MetaFeatures()), ("s", MaxAbsScaler())])))
    return FeatureUnion(parts)


def build_features(cfg: dict[str, Any], min_df: int = 1) -> FeatureUnion:
    """Feature step used by the training pipeline: the method named in ``features.method``."""
    return feature_extraction(cfg["features"].get("method", DEFAULT_METHOD), cfg, min_df)
