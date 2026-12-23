"""Temperature scaling and threshold selection — fitted on the calibration split only.

Threshold candidates are the full set of distinct calibration scores (ROC breakpoints) plus
midpoints and the two open ends, so no coarse grid floor can bind. Every sweep can be dumped to
CSV and selected thresholds at the extremes of the candidate set are flagged.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


LOG_T_BOUND = 12.0  # Phase 4.5: widened from 4 (protectai-v2 and the 0.5B judge hit e^4); flag if still at bound


def fit_temperature(logits: np.ndarray, labels: np.ndarray, bound: float = LOG_T_BOUND) -> float:
    """Minimise binary NLL of sigmoid(logit / T) over log T in [-bound, bound]."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)

    def nll(log_t: float) -> float:
        p = np.clip(_sig(z / np.exp(log_t)), 1e-12, 1 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    res = minimize_scalar(nll, bounds=(-bound, bound), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(res.x))


def candidate_thresholds(scores: np.ndarray) -> np.ndarray:
    u = np.unique(np.asarray(scores, dtype=np.float64))
    mids = (u[1:] + u[:-1]) / 2 if len(u) > 1 else np.array([])
    lo = np.nextafter(u[0], -np.inf) if len(u) else 0.0
    hi = np.nextafter(u[-1], np.inf) if len(u) else 1.0
    return np.unique(np.concatenate([[lo], u, mids, [hi]]))


@dataclass
class ThresholdChoice:
    threshold: float
    at_candidate_floor: bool
    at_candidate_ceiling: bool
    n_candidates: int


def _flag(t: float, cands: np.ndarray) -> ThresholdChoice:
    return ThresholdChoice(float(t), bool(t <= cands[0]), bool(t >= cands[-1]), int(len(cands)))


def sweep(scores: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """Rule: predict positive iff score >= t. Returns arrays over all candidates."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(int)
    c = candidate_thresholds(s)
    order = np.sort(s[y == 1])
    neg = np.sort(s[y == 0])
    n_pos, n_neg = max(len(order), 1), max(len(neg), 1)
    tp = len(order) - np.searchsorted(order, c, side="left")
    fp = len(neg) - np.searchsorted(neg, c, side="left")
    fn = len(order) - tp
    tn = len(neg) - fp
    tpr, fpr = tp / n_pos, fp / n_neg
    prec_pos = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    f1_pos = np.divide(2 * prec_pos * tpr, prec_pos + tpr, out=np.zeros_like(tpr, dtype=float), where=(prec_pos + tpr) > 0)
    prec_neg = np.divide(tn, tn + fn, out=np.zeros_like(tn, dtype=float), where=(tn + fn) > 0)
    tnr = tn / n_neg
    f1_neg = np.divide(2 * prec_neg * tnr, prec_neg + tnr, out=np.zeros_like(tnr, dtype=float), where=(prec_neg + tnr) > 0)
    return {"threshold": c, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "tpr": tpr, "fpr": fpr,
            "macro_f1": (f1_pos + f1_neg) / 2}


def select_macro_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[ThresholdChoice, dict[str, np.ndarray]]:
    sw = sweep(scores, labels)
    best = np.flatnonzero(sw["macro_f1"] == sw["macro_f1"].max())
    i = best[len(best) // 2]  # median of tied optimum interval: no tie-break toward a grid end
    return _flag(sw["threshold"][i], sw["threshold"]), sw


def select_tau_high(scores: np.ndarray, labels: np.ndarray, max_fpr: float) -> tuple[ThresholdChoice, dict[str, np.ndarray]]:
    """Smallest threshold whose BLOCK false-positive rate (score >= t on benign) is <= max_fpr."""
    sw = sweep(scores, labels)
    ok = np.flatnonzero(sw["fpr"] <= max_fpr)
    i = ok[0]  # candidates ascending; fpr non-increasing
    return _flag(sw["threshold"][i], sw["threshold"]), sw


def select_tau_low(scores: np.ndarray, labels: np.ndarray, max_leak: float) -> ThresholdChoice:
    """Largest threshold t such that the fraction of attacks with score <= t is <= max_leak."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels).astype(int)
    c = candidate_thresholds(s)
    pos = np.sort(s[y == 1])
    leak = np.searchsorted(pos, c, side="right") / max(len(pos), 1)
    ok = np.flatnonzero(leak <= max_leak)
    i = ok[-1] if len(ok) else 0
    return _flag(c[i], c)


def threshold_at_fpr(scores: np.ndarray, labels: np.ndarray, target_fpr: float) -> float:
    ch, _ = select_tau_high(scores, labels, target_fpr)
    return ch.threshold
