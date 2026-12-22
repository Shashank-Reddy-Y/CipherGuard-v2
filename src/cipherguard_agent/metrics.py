"""One metric module for every model (identical definitions across the harness)."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def safe_auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def safe_auprc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y)
    return float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def macro_f1_at(y: np.ndarray, s: np.ndarray, t: float) -> float:
    y = np.asarray(y).astype(int)
    p = (np.asarray(s) >= t).astype(int)
    f = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        if tp + fp + fn == 0:
            continue
        f.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)) if f else float("nan")


def recall_at_fpr(y: np.ndarray, s: np.ndarray, target: float) -> float:
    """Max TPR over ROC operating points with FPR <= target (on the evaluated set itself, oracle)."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def rates_at(y: np.ndarray, s: np.ndarray, t: float) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(s) >= t
    pos, neg = y == 1, y == 0
    return {
        "tpr": float(p[pos].mean()) if pos.any() else float("nan"),
        "fpr": float(p[neg].mean()) if neg.any() else float("nan"),
        "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
    }


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def bootstrap_ci(fn, *arrays: np.ndarray, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05,
                 stratify: np.ndarray | None = None) -> tuple[float, float, float]:
    """Percentile bootstrap. fn(*resampled_arrays) -> float. Stratified by label if given."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    point = fn(*arrays)
    if stratify is not None:
        groups = [np.flatnonzero(stratify == g) for g in np.unique(stratify)]
    stats = np.empty(n_boot)
    for b in range(n_boot):
        if stratify is not None:
            idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        else:
            idx = rng.integers(0, n, n)
        stats[b] = fn(*(a[idx] for a in arrays))
    stats = stats[np.isfinite(stats)]
    if len(stats) == 0:
        return float(point), float("nan"), float("nan")
    return float(point), float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) two-sided McNemar test on paired correctness vectors."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum(a & ~b))  # A right, B wrong
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    p = 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(n01, n10), n, 0.5)))
    return {"a_only_correct": n01, "b_only_correct": n10, "p_value": p}


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return [float(x) for x in adj]


def percentiles(xs: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(xs, dtype=float)
    if a.size == 0:
        return {"p50": math.nan, "p95": math.nan, "p99": math.nan, "mean": math.nan, "n": 0}
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
            "p99": float(np.percentile(a, 99)), "mean": float(a.mean()), "n": int(a.size)}
