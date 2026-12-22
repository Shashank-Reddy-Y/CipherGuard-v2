"""Unified classifier adapter interface.

Every adapter exposes ``predict_logits(texts) -> np.ndarray`` returning log-odds of the positive
("injection") class, and ``predict_proba`` derived from it. Optional ``word_importance`` provides a
probe/gradient guide for attribution.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ScoreModel(Protocol):
    name: str

    def predict_logits(self, texts: list[str]) -> np.ndarray: ...


def proba(model: ScoreModel, texts: list[str], temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(model.predict_logits(texts), dtype=np.float64) / temperature
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def logit_from_proba(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    return np.log(p / (1 - p))
