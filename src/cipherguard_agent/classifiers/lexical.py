"""Lexical baselines: TF-IDF + L2 logistic regression, TF-IDF + MLP(32 ReLU)."""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from . import logit_from_proba

TFIDF_KW = dict(ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=50_000, lowercase=True,
                token_pattern=r"(?u)\b\w+\b")


class TfidfLogReg:
    def __init__(self, C: float = 1.0, seed: int = 0) -> None:
        self.name = "tfidf_logreg"
        self.vec = TfidfVectorizer(**TFIDF_KW)
        self.clf = LogisticRegression(C=C, penalty="l2", max_iter=2000, class_weight="balanced", random_state=seed)

    def fit(self, texts: list[str], y: np.ndarray) -> "TfidfLogReg":
        self.clf.fit(self.vec.fit_transform(texts), y)
        return self

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        return self.clf.decision_function(self.vec.transform(texts)).astype(np.float64)

    def word_importance(self, text: str, spans: list[tuple[int, int]]) -> np.ndarray:
        """Exact linear probe: sum of coef * tfidf over unigram features matching each word."""
        x = self.vec.transform([text])
        vocab = self.vec.vocabulary_
        coef = self.clf.coef_[0]
        row = dict(zip(x.indices, x.data))
        imp = np.zeros(len(spans))
        for i, (s, e) in enumerate(spans):
            for w in re.findall(r"(?u)\b\w+\b", text[s:e].lower()):
                j = vocab.get(w)
                if j is not None:
                    imp[i] += coef[j] * row.get(j, 0.0)
        return imp


class TfidfMLP:
    def __init__(self, seed: int = 0, hidden: int = 32) -> None:
        self.name = f"tfidf_mlp_s{seed}"
        self.vec = TfidfVectorizer(**TFIDF_KW)
        self.clf = MLPClassifier(hidden_layer_sizes=(hidden,), activation="relu", solver="adam",
                                 early_stopping=True, validation_fraction=0.1, max_iter=200, random_state=seed)

    def fit(self, texts: list[str], y: np.ndarray) -> "TfidfMLP":
        self.clf.fit(self.vec.fit_transform(texts), y)
        return self

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        return logit_from_proba(self.clf.predict_proba(self.vec.transform(texts))[:, 1])
