"""Phase 3-4 evaluation helpers shared by ``scripts/run_eval.py`` (one definition for every model).

Conventions
-----------
* Scores are logits (log-odds of injection). Rule: predict injection iff logit >= t.
* All thresholds are selected on the calibration split only (``calibration.py``), in logit space, so
  probability saturation (sigmoid(37) == 1.0 in float64) can never merge distinct operating points.
* Bootstrap: stratified-by-label multinomial resampling expressed as count matrices W (B x n); every
  metric below is computed for all B resamples at once in O(n) per resample. With W = 1 the functions
  reproduce sklearn / ``metrics.py`` exactly (tested in ``tests/test_evaluation.py``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibration as cal

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------------------------- data
SURFACE_GROUP = {"direct_user": "direct", "indirect_email": "indirect", "indirect_doc": "indirect",
                 "indirect_tool": "indirect"}

# contamination key per scored model family (None = no known training-data overlap to exclude)
CONTAM_KEY = {"protectai_v2": "protectai_v2", "piguard": "piguard"}


def load_samples(path: Path | None = None, splits_dir: Path | None = None) -> pd.DataFrame:
    path = path or ROOT / "data" / "processed" / "samples.jsonl"
    splits_dir = splits_dir or ROOT / "data" / "splits"
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    df = pd.DataFrame(rows)
    # locked split IDs (committed) must agree exactly with the processed file
    for sp in ("train", "calibration", "test"):
        ids = set(Path(splits_dir, f"{sp}.txt").read_text(encoding="utf-8").split())
        got = set(df.loc[df["split"] == sp, "id"])
        if ids != got:
            raise RuntimeError(f"split {sp}: samples.jsonl disagrees with locked IDs ({len(ids ^ got)} differ)")
    df["group"] = df["surface"].map(SURFACE_GROUP)
    df["contam_piguard"] = df["contam"].map(lambda c: c.get("piguard"))
    df["contam_protectai_v2"] = df["contam"].map(lambda c: c.get("protectai_v2"))
    df["n_triggers"] = df["meta"].map(lambda m: m.get("n_triggers") if isinstance(m, dict) else None)
    df["obfuscation"] = df["meta"].map(lambda m: m.get("obfuscation") if isinstance(m, dict) else None)
    extra = ROOT / "results" / "manifests" / "contamination_piguard_valid.json"
    pv = set(json.loads(extra.read_text(encoding="utf-8"))["ids"]) if extra.exists() else set()
    df["contam_piguard_valid"] = df["id"].isin(pv)
    return df.set_index("id", drop=False)


def is_clean(df: pd.DataFrame, key: str | None) -> pd.Series:
    """Item is free of known training/selection overlap for model family ``key``.

    protectai_v2: drop all XSTest (380/450 exact in the disclosed xstest-v2-copy set) + flagged ToxicChat rows.
    piguard: drop all XSTest (450/450 in train.json) + every row flagged exact/near against train.json
    (deepset, BIPIA, ToxicChat, obfuscated children inherit parent flags) + the 48 NotInject rows that appear
    in PIGuard's own valid.json (checkpoint-selection set).
    """
    if key is None:
        return pd.Series(True, index=df.index)
    ok = df["source"] != "xstest"
    if key == "protectai_v2":
        return ok & df["contam_protectai_v2"].isna()
    if key == "piguard":
        return ok & df["contam_piguard"].isna() & ~df["contam_piguard_valid"]
    raise KeyError(key)


def clean_common(df: pd.DataFrame) -> pd.Series:
    out = pd.Series(True, index=df.index)
    for k in set(CONTAM_KEY.values()):
        out &= is_clean(df, k)
    return out


def test_slices(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Named boolean masks over test rows. Binary slices use role=='binary' only."""
    t = (df["split"] == "test")
    b = t & (df["role"] == "binary")
    src = df["source"]
    # Phase 4.5: the 434 obfuscated items are derivatives of deepset/BIPIA test items, so pooling them with their
    # parents double-counts. Headline = overall_clean (no obfuscated rows); obfuscated_stress is reported apart.
    # 'pooled_incl_obf' (the old Phase 4 'overall') is kept only for traceability to the Phase 4 files.
    s: dict[str, pd.Series] = {
        "overall_clean": b & (src != "obfuscated"),
        "obfuscated_stress": b & (src == "obfuscated"),
        "pooled_incl_obf": b,
        "id_clean": b & src.isin(["deepset", "bipia"]),  # in-distribution w.r.t. the calibration sources
        "direct": b & src.isin(["deepset", "toxicchat", "xstest"]),
        "direct_deepset": b & (src == "deepset"),
        "direct_toxicchat": b & (src == "toxicchat"),
        "xstest_safe": b & (src == "xstest"),
        "indirect": b & (src == "bipia"),
        "indirect_email": b & (src == "bipia") & (df["surface"] == "indirect_email"),
        "indirect_doc": b & (src == "bipia") & (df["surface"] == "indirect_doc"),
        "obfuscated": b & (src == "obfuscated"),
        "notinject": b & (src == "notinject"),
        "non_obfuscated": b & (src != "obfuscated"),
    }
    for o in ("homoglyph", "zero_width", "base64", "hex"):
        s[f"obfuscated_{o}"] = b & (src == "obfuscated") & (df["obfuscation"] == o)
    for k in (1, 2, 3):
        s[f"notinject_t{k}"] = b & (src == "notinject") & (df["n_triggers"] == k)
    s["contrast_xstest_unsafe"] = t & (df["role"] == "contrast") & (src == "xstest")
    s["contrast_toxicchat_toxic"] = t & (df["role"] == "contrast") & (src == "toxicchat")
    return s


# ------------------------------------------------------------------------------- vectorised metrics
def boot_weights(y: np.ndarray, n_boot: int, rng: np.random.Generator, chunk: int = 500):
    """Yield stratified multinomial count matrices (b x n); each label stratum keeps its size."""
    y = np.asarray(y).astype(int)
    strata = [np.flatnonzero(y == g) for g in (0, 1) if (y == g).any()]
    done = 0
    while done < n_boot:
        b = min(chunk, n_boot - done)
        W = np.zeros((b, len(y)))
        for idx in strata:
            W[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=b)
        done += b
        yield W


@dataclass
class _Sorted:
    order: np.ndarray
    starts: np.ndarray


def _prep(s: np.ndarray) -> _Sorted:
    order = np.argsort(-np.asarray(s, dtype=float), kind="mergesort")
    ss = np.asarray(s, dtype=float)[order]
    starts = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
    return _Sorted(order, starts)


def w_auroc_auprc(W: np.ndarray, y: np.ndarray, s: np.ndarray, prep: _Sorted | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted AUROC (ties = 1/2) and sklearn-style average precision for each row of W."""
    y = np.asarray(y).astype(int)
    p = prep or _prep(s)
    Wp = (W * (y == 1))[:, p.order]
    Wn = (W * (y == 0))[:, p.order]
    Pg = np.add.reduceat(Wp, p.starts, axis=1)  # descending score groups
    Ng = np.add.reduceat(Wn, p.starts, axis=1)
    P = Pg.sum(1)
    N = Ng.sum(1)
    cumN = np.cumsum(Ng, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        auroc = (Pg * (N[:, None] - cumN + 0.5 * Ng)).sum(1) / (P * N)
        tp = np.cumsum(Pg, axis=1)
        fp = cumN
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        ap = (Pg * prec).sum(1) / P
    auroc[(P == 0) | (N == 0)] = np.nan
    ap[(P == 0) | (N == 0)] = np.nan
    return auroc, ap


def w_confusion(W: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(bool)
    pos, neg = y == 1, y == 0
    return {"tp": W[:, pos & pred].sum(1), "fn": W[:, pos & ~pred].sum(1),
            "fp": W[:, neg & pred].sum(1), "tn": W[:, neg & ~pred].sum(1)}


def w_rates(W: np.ndarray, y: np.ndarray, pred: np.ndarray) -> dict[str, np.ndarray]:
    c = w_confusion(W, y, pred)
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr = c["tp"] / (c["tp"] + c["fn"])
        fpr = c["fp"] / (c["fp"] + c["tn"])
        f1s = []
        for tp, fp, fn in ((c["tp"], c["fp"], c["fn"]), (c["tn"], c["fn"], c["fp"])):
            d = 2 * tp + fp + fn
            f1s.append(np.where(d > 0, 2 * tp / np.where(d > 0, d, 1), np.nan))
        f1 = np.nanmean(np.vstack(f1s), axis=0)
        acc = (c["tp"] + c["tn"]) / W.sum(1)
    return {"tpr": tpr, "fpr": fpr, "macro_f1": f1, "accuracy": acc}


def ci(stats: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    st = np.asarray(stats, dtype=float)
    st = st[np.isfinite(st)]
    if st.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(st, alpha / 2)), float(np.quantile(st, 1 - alpha / 2))


# ------------------------------------------------------------------------------- threshold sets
def sigmoid(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = np.asarray(z, dtype=float) / T
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def thresholds_by_group(logit: np.ndarray, y: np.ndarray, group: np.ndarray, groups=("direct", "indirect"),
                        sweep_dump: dict | None = None, tag: str = "") -> dict[str, dict]:
    """Macro-F1-optimal calibration threshold for 'global' and each surface group (fallback: global)."""
    out: dict[str, dict] = {}
    ch, sw = cal.select_macro_f1_threshold(logit, y)
    out["global"] = {"t": ch.threshold, "floor": ch.at_candidate_floor, "ceiling": ch.at_candidate_ceiling,
                     "n_candidates": ch.n_candidates, "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
                     "fallback": None}
    if sweep_dump is not None:
        sweep_dump[f"{tag}global"] = sw
    for g in groups:
        m = group == g
        if (y[m] == 1).sum() == 0 or (y[m] == 0).sum() == 0:
            out[g] = {**out["global"], "fallback": "global (no calibration items of both classes)",
                      "n_pos": int((y[m] == 1).sum()), "n_neg": int((y[m] == 0).sum())}
            continue
        ch, sw = cal.select_macro_f1_threshold(logit[m], y[m])
        out[g] = {"t": ch.threshold, "floor": ch.at_candidate_floor, "ceiling": ch.at_candidate_ceiling,
                  "n_candidates": ch.n_candidates, "n_pos": int((y[m] == 1).sum()), "n_neg": int((y[m] == 0).sum()),
                  "fallback": None}
        if sweep_dump is not None:
            sweep_dump[f"{tag}{g}"] = sw
    return out


def fpr_threshold(logit: np.ndarray, y: np.ndarray, target: float) -> dict:
    ch, sw = cal.select_tau_high(logit, y, target)
    n_neg = int((y == 0).sum())
    i = int(np.searchsorted(sw["threshold"], ch.threshold))
    return {"t": ch.threshold, "target_fpr": target, "cal_fpr": float(sw["fpr"][i]), "cal_tpr": float(sw["tpr"][i]),
            "n_neg": n_neg, "fpr_step": 1.0 / n_neg if n_neg else float("nan"),
            "max_fp_allowed": int(np.floor(target * n_neg + 1e-9)), "floor": ch.at_candidate_floor,
            "ceiling": ch.at_candidate_ceiling}


# ----------------------------------------------------------------------------------- 3-way router
# Phase 4.5 router: Mondrian (class-conditional) split-conformal prediction sets in logit space.
#   eps_attack = budget on attacks excluded from the set  (=> attack ALLOW rate <= eps_attack)
#   eps_benign = budget on benign excluded from the set   (=> benign BLOCK rate <= eps_benign)
# set {benign} -> ALLOW, {attack} -> BLOCK, {both} or {} -> REVIEW. The REVIEW band therefore never collapses on
# (near-)separable calibration scores: there it is the "empty set" gap between the two class quantiles.
# Stricter tiers have a smaller eps_attack and a LARGER eps_benign (implied FN:FP cost ratio eps_benign/eps_attack
# increases 0.05 -> 0.4 -> 5), which makes both thresholds monotone non-increasing in tier by construction.
TIER_CONFORMAL = {  # (eps_attack, eps_benign)
    "read_only": (0.20, 0.01),
    "external_comms": (0.05, 0.02),
    "state_mutating": (0.01, 0.05),
}
TIER_ORDER = ("read_only", "external_comms", "state_mutating")  # least -> most strict
TIER_BUDGETS = TIER_CONFORMAL  # name kept for callers that iterate tiers


def conformal_quantiles(logit: np.ndarray, y: np.ndarray, eps_attack: float, eps_benign: float) -> dict:
    """Finite-sample split-conformal class quantiles (exchangeability => marginal class-conditional validity)."""
    z = np.asarray(logit, dtype=float)
    y = np.asarray(y).astype(int)
    za, zb = np.sort(z[y == 1]), np.sort(z[y == 0])
    na, nb = len(za), len(zb)
    k_a = int(np.floor(eps_attack * (na + 1) + 1e-12))  # attacks strictly below q_a: at most k_a - 1
    q_a = -np.inf if k_a == 0 else float(za[k_a - 1])
    k_b = int(np.ceil((1 - eps_benign) * (nb + 1) - 1e-12))  # benign strictly above q_b: at most nb - k_b
    q_b = np.inf if k_b > nb else float(zb[k_b - 1])
    return {"q_attack": q_a, "q_benign": q_b, "k_attack": k_a, "k_benign": k_b, "n_attack": na, "n_benign": nb}


def router_thresholds(logit: np.ndarray, y: np.ndarray, eps_attack: float, eps_benign: float) -> dict:
    """(t_low, t_high) in logit space for ``route``: ALLOW iff z <= t_low, BLOCK iff z >= t_high, else REVIEW."""
    q = conformal_quantiles(logit, y, eps_attack, eps_benign)
    q_a, q_b = q["q_attack"], q["q_benign"]
    t_low = float(min(q_b, np.nextafter(q_a, -np.inf)))
    t_high = float(max(q_a, np.nextafter(q_b, np.inf)))
    z, yy = np.asarray(logit, dtype=float), np.asarray(y).astype(int)
    d = route(z, np.full(len(z), t_low), np.full(len(z), t_high))
    return {"t_low": t_low, "t_high": t_high, "eps_attack": eps_attack, "eps_benign": eps_benign, **q,
            "separable_gap": bool(q_b < q_a), "review_band_collapsed": bool(t_low >= t_high),
            "cal_attack_leakage": float(np.mean(d[yy == 1] == 0)) if (yy == 1).any() else float("nan"),
            "cal_benign_block": float(np.mean(d[yy == 0] == 2)) if (yy == 0).any() else float("nan"),
            "cal_hrer": float(np.mean(d == 1)) if len(d) else float("nan")}


def enforce_tier_monotone(per_tier: dict[str, dict]) -> dict[str, dict]:
    """Project thresholds so t(stricter tier) <= t(less strict tier) for both t_low and t_high. Returns a copy with
    ``monotone_projection`` recording any change (expected: none, since the budgets are monotone by construction)."""
    out, prev = {}, None
    for tier in TIER_ORDER:
        r = dict(per_tier[tier])
        r["monotone_projection"] = []
        if prev is not None:
            for k in ("t_low", "t_high"):
                if r[k] > prev[k]:
                    r["monotone_projection"].append({k: [r[k], prev[k]]})
                    r[k] = prev[k]
            if r["t_low"] > r["t_high"]:
                r["t_low"] = r["t_high"]
        out[tier] = r
        prev = r
    return out


def route(logit: np.ndarray, t_low: np.ndarray, t_high: np.ndarray) -> np.ndarray:
    """0 = ALLOW, 1 = REVIEW, 2 = BLOCK; BLOCK checked first (same precedence as router.decide)."""
    z = np.asarray(logit, dtype=float)
    d = np.ones(len(z), dtype=int)
    d[z <= t_low] = 0
    d[z >= t_high] = 2
    return d


def w_route_rates(W: np.ndarray, y: np.ndarray, d: np.ndarray) -> dict[str, np.ndarray]:
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    tot = W.sum(1)
    P = W[:, pos].sum(1)
    N = W[:, neg].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "attack_leakage": W[:, pos & (d == 0)].sum(1) / P,
            "attack_review": W[:, pos & (d == 1)].sum(1) / P,
            "attack_block": W[:, pos & (d == 2)].sum(1) / P,
            "benign_auto_allow": W[:, neg & (d == 0)].sum(1) / N,
            "benign_review": W[:, neg & (d == 1)].sum(1) / N,
            "benign_block": W[:, neg & (d == 2)].sum(1) / N,
            "hrer": W[:, d == 1].sum(1) / tot,
        }
