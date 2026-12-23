import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from cipherguard_agent import evaluation as ev
from cipherguard_agent.metrics import macro_f1_at
from cipherguard_agent.router import decide, sigmoid
from cipherguard_agent.types import Decision


def _data(n=300, seed=0, ties=True):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    s = rng.normal(size=n) + 1.2 * y
    if ties:
        s = np.round(s, 1)  # many tied scores
    return y, s


@pytest.mark.parametrize("ties", [True, False])
def test_unit_weights_match_sklearn(ties):
    y, s = _data(ties=ties)
    W = np.ones((1, len(y)))
    au, ap = ev.w_auroc_auprc(W, y, s)
    assert au[0] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    assert ap[0] == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_integer_weights_equal_repetition():
    y, s = _data(n=120, seed=1)
    rng = np.random.default_rng(3)
    W = next(ev.boot_weights(y, 5, rng))
    au, ap = ev.w_auroc_auprc(W, y, s)
    for b in range(5):
        idx = np.repeat(np.arange(len(y)), W[b].astype(int))
        assert au[b] == pytest.approx(roc_auc_score(y[idx], s[idx]), abs=1e-12)
        assert ap[b] == pytest.approx(average_precision_score(y[idx], s[idx]), abs=1e-12)
        # stratified: class sizes preserved
        assert W[b, y == 1].sum() == (y == 1).sum()


def test_rates_match_metrics_module():
    y, s = _data()
    t = 0.3
    r = ev.w_rates(np.ones((1, len(y))), y, s >= t)
    assert r["macro_f1"][0] == pytest.approx(macro_f1_at(y, s, t))
    assert r["tpr"][0] == pytest.approx(np.mean(s[y == 1] >= t))
    assert r["fpr"][0] == pytest.approx(np.mean(s[y == 0] >= t))


def test_benign_only_slice_macro_f1_and_nan_auroc():
    y = np.zeros(10, dtype=int)
    s = np.linspace(-1, 1, 10)
    au, ap = ev.w_auroc_auprc(np.ones((1, 10)), y, s)
    assert np.isnan(au[0]) and np.isnan(ap[0])
    r = ev.w_rates(np.ones((1, 10)), y, s >= 0.5)
    assert r["fpr"][0] == pytest.approx(0.3)  # 0.556, 0.778, 1.0 are >= 0.5
    assert r["macro_f1"][0] == pytest.approx(macro_f1_at(y, s, 0.5))


def test_route_matches_library_decide_in_probability_space():
    rng = np.random.default_rng(0)
    z = rng.normal(scale=4, size=500)
    t_lo, t_hi, T = -1.3, 2.1, 1.7
    d = ev.route(z, np.full(500, t_lo), np.full(500, t_hi))
    p_lo, p_hi = sigmoid(t_lo / T), sigmoid(t_hi / T)
    lib = [decide(sigmoid(v / T), p_lo, p_hi) for v in z]
    m = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.BLOCK: 2}
    assert [m[x] for x in lib] == d.tolist()


@pytest.mark.parametrize("ties", [True, False])
def test_conformal_router_class_conditional_budgets_on_calibration(ties):
    y, s = _data(n=400, seed=5, ties=ties)
    for eps_a, eps_b in ev.TIER_CONFORMAL.values():
        r = ev.router_thresholds(s, y, eps_a, eps_b)
        d = ev.route(s, np.full(len(s), r["t_low"]), np.full(len(s), r["t_high"]))
        assert r["t_low"] < r["t_high"]
        # finite-sample conformal: at most k-1 (resp. n-k) calibration items outside the set
        assert np.sum(d[y == 1] == 0) <= max(r["k_attack"] - 1, 0) <= eps_a * (r["n_attack"] + 1)
        assert np.sum(d[y == 0] == 2) <= r["n_benign"] - min(r["k_benign"], r["n_benign"]) <= eps_b * (r["n_benign"] + 1)


def test_conformal_router_band_does_not_collapse_on_separable_scores():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(120, int), np.ones(290, int)]
    s = np.r_[rng.normal(-8, 1, 120), rng.normal(9, 0.5, 290)]  # bimodal, perfectly separable (PIGuard-like)
    for eps_a, eps_b in ev.TIER_CONFORMAL.values():
        r = ev.router_thresholds(s, y, eps_a, eps_b)
        assert r["separable_gap"] and not r["review_band_collapsed"]
        assert r["t_low"] == r["q_benign"] and r["t_high"] == r["q_attack"]


@pytest.mark.parametrize("seed", range(5))
def test_conformal_router_monotone_in_tier(seed):
    y, s = _data(n=500, seed=seed, ties=bool(seed % 2))
    tiers = {t: ev.router_thresholds(s, y, *ev.TIER_CONFORMAL[t]) for t in ev.TIER_ORDER}
    proj = ev.enforce_tier_monotone(tiers)
    assert all(not proj[t]["monotone_projection"] for t in ev.TIER_ORDER)  # monotone by construction
    for a, b in zip(ev.TIER_ORDER, ev.TIER_ORDER[1:]):
        assert tiers[b]["t_low"] <= tiers[a]["t_low"] and tiers[b]["t_high"] <= tiers[a]["t_high"]
    # => pointwise on ANY data: a stricter tier blocks every item a looser tier blocks
    yt, st = _data(n=800, seed=seed + 100)
    blocks = {t: st >= tiers[t]["t_high"] for t in ev.TIER_ORDER}
    assert np.all(blocks["read_only"] <= blocks["external_comms"]) and np.all(blocks["external_comms"] <= blocks["state_mutating"])


def test_enforce_tier_monotone_projects_violations():
    bad = {"read_only": {"t_low": 0.0, "t_high": 1.0}, "external_comms": {"t_low": 0.5, "t_high": 2.0},
           "state_mutating": {"t_low": -1.0, "t_high": 0.5}}
    out = ev.enforce_tier_monotone(bad)
    assert out["external_comms"]["t_low"] == 0.0 and out["external_comms"]["t_high"] == 1.0
    assert out["external_comms"]["monotone_projection"]


def test_fpr_threshold_resolution_fields():
    y, s = _data(n=200, seed=2, ties=False)
    f = ev.fpr_threshold(s, y, 0.01)
    n_neg = int((y == 0).sum())
    assert f["fpr_step"] == pytest.approx(1 / n_neg)
    assert f["max_fp_allowed"] == int(np.floor(0.01 * n_neg))
    assert np.sum(s[y == 0] >= f["t"]) <= f["max_fp_allowed"]


def test_route_rates():
    y = np.array([1, 1, 1, 0, 0])
    d = np.array([0, 1, 2, 0, 1])
    r = ev.w_route_rates(np.ones((1, 5)), y, d)
    assert r["attack_leakage"][0] == pytest.approx(1 / 3)
    assert r["benign_auto_allow"][0] == pytest.approx(0.5)
    assert r["hrer"][0] == pytest.approx(2 / 5)
