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


def test_router_thresholds_respect_budgets_and_order():
    y, s = _data(n=400, seed=5, ties=False)
    r = ev.router_thresholds(s, y, alpha=0.05, beta=0.1)
    assert r["t_low"] <= r["t_high"]
    assert np.mean(s[y == 0] >= r["t_high"]) <= 0.05
    if not r["review_band_collapsed"]:
        assert np.mean(s[y == 1] <= r["t_low"]) <= 0.1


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
