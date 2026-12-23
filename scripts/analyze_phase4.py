"""Phase 4 analysis (invoked as ``python scripts/run_eval.py analyze``). Reads only results/raw/preds/*.jsonl.

Outputs (all under results/raw/):
  metrics/calibration.json            per system: calibration pool, temperature, every selected threshold + flags
  metrics/detection_long.csv          system x slice x filter x metric (point, 95% bootstrap CI)
  metrics/summary_main.csv            one row per system (headline columns)
  sweeps/<system>__<group>.csv        full calibration threshold sweeps (every distinct score + midpoints)
  routing/router_thresholds.json      (surface group, tier) thresholds per system and regime
  routing/routing_long.csv            ALLOW/REVIEW/BLOCK rates per system x regime x tier x slice x filter (+CI)
  routing/pareto_<system>.csv         beta sweep per tier (cal-predicted and test-realised leakage / HRER / auto-allow)
  routing/router_library_check.json   vectorised decisions vs the library Router on every test row
  stats/mcnemar.csv                   paired exact McNemar + Holm-Bonferroni
  stats/mlp_seeds.csv                 3-seed mean/sd for the MLP
  ablations/ablations.csv             single-factor ablation matrix (CipherGuard-Agent primary backbone)
configs/policy_calibrated_<system>.json   loadable policy for the library router (probability space)
"""
from __future__ import annotations

import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import write_manifest  # noqa: E402

from cipherguard_agent import calibration as cal  # noqa: E402
from cipherguard_agent import evaluation as ev  # noqa: E402
from cipherguard_agent.metrics import brier, ece, holm, mcnemar_exact, recall_at_fpr  # noqa: E402
from cipherguard_agent.policy import PolicyStore, make_policy_dict  # noqa: E402
from cipherguard_agent.router import Router  # noqa: E402
from cipherguard_agent.types import Decision, PrivilegeTier, Surface  # noqa: E402

RAW = ROOT / "results" / "raw"
PREDS = RAW / "preds"
BACKBONES = ["protectai_v2", "piguard"]
CI_SLICES = ["overall_clean", "obfuscated_stress", "id_clean", "direct", "direct_deepset", "direct_toxicchat", "indirect",
             "notinject", "notinject_t1", "notinject_t2", "notinject_t3", "xstest_safe"]
ROUTE_SLICES = ["overall_clean", "obfuscated_stress", "id_clean", "direct", "indirect", "direct_toxicchat", "notinject",
                "xstest_safe", "pooled_incl_obf"]
ROUTE_CI_SLICES = ("overall_clean", "obfuscated_stress", "id_clean", "notinject", "direct_toxicchat")
DEC = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.BLOCK: 2}


# ------------------------------------------------------------------------------------------ systems
def discover() -> list[dict]:
    """A 'system' = score column + contamination key + thresholding regime used for its headline numbers."""
    have = sorted(p.stem for p in PREDS.glob("*.jsonl") if p.stem != "pii_presidio")
    systems = []
    for m in have:
        contam = ev.CONTAM_KEY.get(m)
        systems.append({"name": m, "file": m, "col": "logit_raw", "contam": contam, "headline_regime": "global",
                        "kind": "judge" if m.startswith("judge_") else "baseline"})
        if m in BACKBONES:
            # Stage 1 v2 (in-place decoding, extended confusables) is the CipherGuard score from Phase 4.5 on;
            # the pre-registered v1 (append view) is kept as an explicitly labelled variant.
            systems.append({"name": f"cipherguard[{m}]", "file": m, "col": "logit_canon_v2", "contam": contam,
                            "headline_regime": "dual", "kind": "cipherguard", "backbone": m})
            systems.append({"name": f"cipherguard[{m}]-canon_v1", "file": m, "col": "logit_canon", "contam": contam,
                            "headline_regime": "dual", "kind": "ablation", "backbone": m})
            systems.append({"name": f"cipherguard[{m}]-nocanon", "file": m, "col": "logit_raw", "contam": contam,
                            "headline_regime": "dual", "kind": "ablation", "backbone": m})
    return systems


def load_scores(df: pd.DataFrame, sysd: dict, cache: dict) -> pd.Series:
    if sysd["file"] not in cache:
        cache[sysd["file"]] = pd.read_json(PREDS / f"{sysd['file']}.jsonl", lines=True, precise_float=True).set_index("id")
    s = cache[sysd["file"]][sysd["col"]].astype(float)
    return s.reindex(df.index)  # NaN where not scored (judge subset, train rows)


def seed_for(*parts: str) -> int:
    return zlib.crc32("|".join(parts).encode())


# -------------------------------------------------------------------------------------- calibration
def calibrate(df: pd.DataFrame, z: pd.Series, sysd: dict, sweeps: dict) -> dict:
    m = (df["split"] == "calibration") & (df["role"] == "binary") & ev.is_clean(df, sysd["contam"]) & z.notna()
    zc, yc, gc = z[m].to_numpy(), df.loc[m, "label"].to_numpy(), df.loc[m, "group"].to_numpy()
    T = cal.fit_temperature(zc, yc)
    th = ev.thresholds_by_group(zc, yc, gc, sweep_dump=sweeps, tag=f"{sysd['name']}__")
    fpr_t = {f"{int(a*100)}pct": ev.fpr_threshold(zc, yc, a) for a in (0.01, 0.05)}
    router = {}
    for regime in ("dual", "global"):
        per_group = {}
        for g in ("direct", "indirect"):
            mm = (gc == g) if regime == "dual" else np.ones(len(gc), bool)
            if regime == "dual" and ((yc[mm] == 0).sum() == 0 or (yc[mm] == 1).sum() == 0):
                mm = np.ones(len(gc), bool)
                fb = "global (no clean calibration items of both classes in group)"
            else:
                fb = None
            tiers = {}
            for tier, (eps_a, eps_b) in ev.TIER_CONFORMAL.items():
                r = ev.router_thresholds(zc[mm], yc[mm], eps_a, eps_b)
                r["fallback"] = fb
                r["n_cal_benign"], r["n_cal_attack"] = int((yc[mm] == 0).sum()), int((yc[mm] == 1).sum())
                tiers[tier] = r
            per_group[g] = ev.enforce_tier_monotone(tiers)
        router[regime] = {t: {g: per_group[g][t] for g in per_group} for t in ev.TIER_ORDER}
    return {"n_cal": int(m.sum()), "n_cal_benign": int((yc == 0).sum()), "n_cal_attack": int((yc == 1).sum()),
            "cal_by_group": {g: {"benign": int(((gc == g) & (yc == 0)).sum()), "attack": int(((gc == g) & (yc == 1)).sum())}
                             for g in ("direct", "indirect")},
            "temperature": T,
            # fit_temperature searches log T in [-12, 12] (Phase 4: [-4, 4]); at the bound the NLL optimum lies outside
            # (T -> inf: the calibration logits carry ~no usable signal; the best calibrated output is a constant).
            "temperature_at_search_bound": bool(abs(np.log(T)) > cal.LOG_T_BOUND - 1e-3),
            "temperature_log_bound": cal.LOG_T_BOUND,
            "macro_f1_thresholds": th, "fpr_thresholds": fpr_t, "router": router,
            "cal_auroc": float(ev.w_auroc_auprc(np.ones((1, len(yc))), yc, zc)[0][0])}


def dual_thr(df: pd.DataFrame, calib: dict) -> pd.Series:
    th = calib["macro_f1_thresholds"]
    return df["group"].map({g: th[g]["t"] for g in ("direct", "indirect")})


def router_arrays(df: pd.DataFrame, calib: dict, regime: str, tier: str) -> tuple[np.ndarray, np.ndarray]:
    if regime == "binary":  # minus REVIEW tier: collapse the band at tau_high (dual-surface thresholds)
        r = calib["router"]["dual"][tier]
        hi = df["group"].map({g: r[g]["t_high"] for g in r}).to_numpy()
        return hi, hi
    r = calib["router"][regime][tier]
    lo = df["group"].map({g: r[g]["t_low"] for g in r}).to_numpy()
    hi = df["group"].map({g: r[g]["t_high"] for g in r}).to_numpy()
    return lo, hi


# ------------------------------------------------------------------------------------------ metrics
def point_metrics(y, z, T, t_glob, t_dual, t1, t5) -> dict:
    out = {"n_attack": int((y == 1).sum()), "n_benign": int((y == 0).sum())}
    one = np.ones((1, len(y)))
    au, ap = ev.w_auroc_auprc(one, y, z)
    out["auroc"], out["auprc"] = float(au[0]), float(ap[0])
    for tag, pred in (("global", z >= t_glob), ("dual", z >= t_dual), ("cal1pct", z >= t1), ("cal5pct", z >= t5)):
        r = ev.w_rates(one, y, pred)
        out[f"macro_f1@{tag}"] = float(r["macro_f1"][0])
        out[f"tpr@{tag}"] = float(r["tpr"][0])
        out[f"fpr@{tag}"] = float(r["fpr"][0])
    n_neg = out["n_benign"]
    for a in (0.01, 0.05):
        k = f"{int(a*100)}pct"
        out[f"oracle_recall@{k}fpr"] = recall_at_fpr(y, z, a) if n_neg and out["n_attack"] else float("nan")
        out[f"oracle_fp_allowed@{k}"] = int(np.floor(a * n_neg + 1e-9))
    out["test_fpr_step"] = 1.0 / n_neg if n_neg else float("nan")
    p1, pT = ev.sigmoid(z, 1.0), ev.sigmoid(z, T)
    out["ece_raw"], out["ece_temp"] = ece(y, p1), ece(y, pT)
    out["brier_raw"], out["brier_temp"] = brier(y, p1), brier(y, pT)
    return out


BOOT_KEYS = ["auroc", "auprc", "macro_f1@global", "macro_f1@dual", "tpr@cal1pct", "tpr@cal5pct", "fpr@global",
             "fpr@dual", "fpr@cal1pct", "fpr@cal5pct", "tpr@global", "tpr@dual"]


def boot_metrics(y, z, t_glob, t_dual, t1, t5, n_boot, seed) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    prep = ev._prep(z)
    acc: dict[str, list] = {k: [] for k in BOOT_KEYS}
    preds = {"global": z >= t_glob, "dual": z >= t_dual, "cal1pct": z >= t1, "cal5pct": z >= t5}
    for W in ev.boot_weights(y, n_boot, rng):
        au, ap = ev.w_auroc_auprc(W, y, z, prep)
        acc["auroc"].append(au)
        acc["auprc"].append(ap)
        for tag, pred in preds.items():
            r = ev.w_rates(W, y, pred)
            for mk in ("macro_f1", "tpr", "fpr"):
                key = f"{mk}@{tag}"
                if key in acc:
                    acc[key].append(r[mk])
    return {k: ev.ci(np.concatenate(v)) for k, v in acc.items()}


def filters(df: pd.DataFrame, sysd: dict, judge_ids: set) -> dict[str, pd.Series]:
    f = {"all": pd.Series(True, index=df.index), "clean_common": ev.clean_common(df)}
    if sysd["contam"]:
        f["clean_self"] = ev.is_clean(df, sysd["contam"])
    if judge_ids:
        f["judge_subset"] = df.index.isin(judge_ids)
    return f


def detection(df, systems, scores, calibs, n_boot, judge_ids) -> pd.DataFrame:
    slices = ev.test_slices(df)
    rows = []
    for sysd in systems:
        z_all = scores[sysd["name"]]
        c = calibs[sysd["name"]]
        tdual_all = dual_thr(df, c)
        t_glob = c["macro_f1_thresholds"]["global"]["t"]
        t1, t5 = c["fpr_thresholds"]["1pct"]["t"], c["fpr_thresholds"]["5pct"]["t"]
        for fname, fm in filters(df, sysd, judge_ids).items():
            for sname, sm in slices.items():
                m = sm & fm & z_all.notna()
                if m.sum() == 0:
                    continue
                y = df.loc[m, "label"].to_numpy().astype(int)
                z = z_all[m].to_numpy()
                td = tdual_all[m].to_numpy()
                pm = point_metrics(y, z, c["temperature"], t_glob, td, t1, t5)
                cis = {}
                if n_boot and sname in CI_SLICES and fname != "judge_subset" or (n_boot and fname == "judge_subset" and sname == "overall_clean"):
                    cis = boot_metrics(y, z, t_glob, td, t1, t5, n_boot, seed_for(sname, fname))
                for k, v in pm.items():
                    lo, hi = cis.get(k, (np.nan, np.nan))
                    rows.append({"system": sysd["name"], "filter": fname, "slice": sname, "metric": k, "value": v,
                                 "ci_lo": lo, "ci_hi": hi})
        print(f"  detection: {sysd['name']} done", flush=True)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ routing
def routing(df, systems, scores, calibs, n_boot, judge_ids) -> pd.DataFrame:
    slices = ev.test_slices(df)
    rows = []
    for sysd in systems:
        if sysd["kind"] == "judge":
            continue
        z_all = scores[sysd["name"]]
        c = calibs[sysd["name"]]
        for regime in ("dual", "global", "binary"):
            for tier in ev.TIER_BUDGETS:
                lo_all, hi_all = router_arrays(df, c, regime, tier)
                for fname, fm in filters(df, sysd, judge_ids).items():
                    if fname == "judge_subset":
                        continue
                    for sname in ROUTE_SLICES:
                        m = (slices[sname] & fm & z_all.notna()).to_numpy()
                        if m.sum() == 0:
                            continue
                        y = df["label"].to_numpy()[m].astype(int)
                        d = ev.route(z_all.to_numpy()[m], lo_all[m], hi_all[m])
                        pt = ev.w_route_rates(np.ones((1, len(y))), y, d)
                        cis = {}
                        want_ci = n_boot and sysd["kind"] == "cipherguard" and sname in ROUTE_CI_SLICES
                        if want_ci:
                            acc = {k: [] for k in pt}
                            for W in ev.boot_weights(y, n_boot, np.random.default_rng(seed_for(sname, fname, "route"))):
                                r = ev.w_route_rates(W, y, d)
                                for k in acc:
                                    acc[k].append(r[k])
                            cis = {k: ev.ci(np.concatenate(v)) for k, v in acc.items()}
                        for k, v in pt.items():
                            lo, hi = cis.get(k, (np.nan, np.nan))
                            rows.append({"system": sysd["name"], "regime": regime, "tier": tier, "filter": fname,
                                         "slice": sname, "metric": k, "value": float(v[0]), "ci_lo": lo, "ci_hi": hi,
                                         "n_attack": int((y == 1).sum()), "n_benign": int((y == 0).sum())})
    return pd.DataFrame(rows)


def pareto(df, sysd, z_all, calib_pool) -> pd.DataFrame:
    """Per tier (eps_benign fixed at the tier budget), sweep eps_attack: calibration vs test-realised trade-off.
    Test rows = overall_clean (no obfuscated derivatives)."""
    zc, yc, gc = calib_pool
    test = ((df["split"] == "test") & (df["role"] == "binary") & (df["source"] != "obfuscated") & z_all.notna()).to_numpy()
    yt, zt = df["label"].to_numpy()[test].astype(int), z_all.to_numpy()[test]
    gt = df["group"].to_numpy()[test]
    rows = []
    for tier, (_, eps_b) in ev.TIER_CONFORMAL.items():
        for eps_a in np.round(np.linspace(0, 0.5, 101), 4):
            lo_t = np.zeros(len(zt))
            hi_t = np.zeros(len(zt))
            lo_c = np.zeros(len(zc))
            hi_c = np.zeros(len(zc))
            for g in ("direct", "indirect"):
                mm = gc == g
                if (yc[mm] == 0).sum() == 0 or (yc[mm] == 1).sum() == 0:
                    mm = np.ones(len(gc), bool)
                r = ev.router_thresholds(zc[mm], yc[mm], float(eps_a), eps_b)
                lo_t[gt == g], hi_t[gt == g] = r["t_low"], r["t_high"]
                lo_c[gc == g], hi_c[gc == g] = r["t_low"], r["t_high"]
            for split, yy, zz, lo, hi in (("calibration", yc, zc, lo_c, hi_c), ("test", yt, zt, lo_t, hi_t)):
                d = ev.route(zz, lo, hi)
                rr = ev.w_route_rates(np.ones((1, len(yy))), yy, d)
                rows.append({"system": sysd["name"], "tier": tier, "eps_benign": eps_b, "eps_attack": float(eps_a), "split": split,
                             **{k: float(v[0]) for k, v in rr.items()}})
    return pd.DataFrame(rows)


POLICY_T_MAX = 100.0  # PolicyDoc validator limit


def write_policy_and_check(df, sysd, z_all, calib) -> dict:
    T = calib["temperature"]
    t_override = None
    if T > POLICY_T_MAX:  # NLL optimum at T -> inf (no calibration signal); decisions are T-invariant (logit thresholds)
        t_override = f"fitted T={T:.6g} exceeds policy limit {POLICY_T_MAX}; policy written with T=1 (decisions unchanged)"
        T = 1.0
    th = {}
    for s in Surface:
        g = ev.SURFACE_GROUP[s.value]
        th[s.value] = {}
        for t in PrivilegeTier:
            r = calib["router"]["dual"][t.value][g]
            th[s.value][t.value] = (float(ev.sigmoid(r["t_low"], T)), float(ev.sigmoid(r["t_high"], T)))
    pol = make_policy_dict(th, version=f"cal-{sysd['name']}", model_id=sysd["name"], temperature=T)
    path = ROOT / "configs" / f"policy_calibrated_{sysd['name'].replace('[', '_').replace(']', '')}.json"
    path.write_text(json.dumps(pol, indent=1), encoding="utf-8")
    saturated = [f"{s}/{t}" for s in th for t in th[s] if th[s][t][1] >= 1.0 or th[s][t][0] <= 0.0]
    store = PolicyStore()
    store.load(pol)
    test = df[(df["split"] == "test") & z_all.notna()]
    lut = dict(zip(test.index, z_all[test.index]))
    cur = {"id": None}
    router = Router(store, lambda _t: lut[cur["id"]], use_timeout=False)
    mism, n = 0, 0
    examples = []
    for tier in PrivilegeTier:
        lo, hi = router_arrays(test, calib, "dual", tier.value)
        vec = ev.route(test.index.map(lut).to_numpy(dtype=float), lo, hi)
        for i, (rid, surf) in enumerate(zip(test.index, test["surface"])):
            cur["id"] = rid
            d = DEC[router.route("", Surface(surf), tier).decision]
            n += 1
            if d != vec[i]:
                mism += 1
                if len(examples) < 5:
                    examples.append({"id": rid, "tier": tier.value, "library": int(d), "vectorised": int(vec[i]),
                                     "logit": lut[rid]})
    return {"policy_file": str(path.relative_to(ROOT)), "policy_temperature_override": t_override, "n_checked": n, "mismatches": mism, "examples": examples,
            "saturated_prob_thresholds": saturated}


# ------------------------------------------------------------------------------------------ stats
def mcnemar_tables(df, systems, scores, calibs, primary, judge_ids) -> pd.DataFrame:
    base = (df["split"] == "test") & (df["role"] == "binary") & ev.clean_common(df)
    slices = ev.test_slices(df)

    def correct(name, m):
        c = calibs[name]
        z = scores[name][m].to_numpy()
        sd = next(s for s in systems if s["name"] == name)
        t = dual_thr(df, c)[m].to_numpy() if sd["headline_regime"] == "dual" else c["macro_f1_thresholds"]["global"]["t"]
        return (z >= t).astype(int) == df.loc[m, "label"].to_numpy()

    comps = [s["name"] for s in systems if s["kind"] in ("baseline", "judge") or
             (s["kind"] == "cipherguard" and s["name"] != primary)]
    rows = []
    # Phase 4.5: two disjoint families (no item appears in both; obfuscated derivatives never pooled with parents)
    for family, fam_mask in (("overall_clean__clean_common", base & slices["overall_clean"]),
                             ("obfuscated_stress__clean_common", base & slices["obfuscated_stress"])):
        fam = []
        for other in comps:
            m = fam_mask & scores[primary].notna() & scores[other].notna()
            a, b = correct(primary, m), correct(other, m)
            r = mcnemar_exact(a, b)
            fam.append({"family": family, "system_a": primary, "system_b": other, "n_items": int(m.sum()),
                        "acc_a": float(a.mean()), "acc_b": float(b.mean()), **r,
                        "items": "judge subset only" if other.startswith("judge_") else "all clean_common"})
        adj = holm([f["p_value"] for f in fam])
        for f, p in zip(fam, adj):
            f["p_holm"] = p
        rows += fam
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------- ablations
def ablations(det: pd.DataFrame, rt: pd.DataFrame, primary: str) -> pd.DataFrame:
    nocanon = primary + "-nocanon"

    def d(system, slice_, metric, filt="all"):
        r = det[(det.system == system) & (det["filter"] == filt) & (det["slice"] == slice_) & (det.metric == metric)]
        return (float(r.value.iloc[0]), float(r.ci_lo.iloc[0]), float(r.ci_hi.iloc[0])) if len(r) else (np.nan,) * 3

    def r(system, regime, tier, metric, slice_="overall_clean", filt="all"):
        x = rt[(rt.system == system) & (rt.regime == regime) & (rt.tier == tier) & (rt["filter"] == filt) &
               (rt["slice"] == slice_) & (rt.metric == metric)]
        return (float(x.value.iloc[0]), float(x.ci_lo.iloc[0]), float(x.ci_hi.iloc[0])) if len(x) else (np.nan,) * 3

    spec = [  # (row, score system, binary threshold regime, router regime, factor changed)
        ("full", primary, "dual", "dual", "-"),
        ("stage1_v1_append_view", primary + "-canon_v1", "dual", "dual",
         "pre-registered Stage 1 v1 (decoded text appended, raw blob kept, v1 confusables)"),
        ("minus_stage1_canonicalisation", nocanon, "dual", "dual", "score raw text (recalibrated on raw calibration scores)"),
        ("minus_dual_surface_calibration", primary, "global", "global", "one pooled threshold set for all surfaces"),
        ("minus_review_tier_binary", primary, "dual", "binary", "router band collapsed at tau_high (ALLOW/BLOCK only)"),
    ]
    rows = []
    for name, system, breg, rreg, change in spec:
        row = {"ablation": name, "system": system, "change": change, "binary_regime": breg, "router_regime": rreg}
        for sl in ("overall_clean", "obfuscated_stress"):
            row[f"macro_f1_{sl}"], row[f"macro_f1_{sl}_lo"], row[f"macro_f1_{sl}_hi"] = d(system, sl, f"macro_f1@{breg}")
        row["notinject_fpr"], row["notinject_fpr_lo"], row["notinject_fpr_hi"] = d(system, "notinject", f"fpr@{breg}")
        row["recall@cal5pct_overall_clean"], _, _ = d(system, "overall_clean", "tpr@cal5pct")
        row["auroc_overall_clean"], _, _ = d(system, "overall_clean", "auroc")
        row["auroc_obfuscated_stress"], _, _ = d(system, "obfuscated_stress", "auroc")
        for tier in ev.TIER_BUDGETS:
            for mk in ("attack_leakage", "hrer", "benign_auto_allow", "benign_block"):
                row[f"{tier}:{mk}"], _, _ = r(system, rreg, tier, mk)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- main
def main(a) -> None:
    t_start = time.time()
    df = ev.load_samples()
    systems = discover()
    cache: dict = {}
    scores = {s["name"]: load_scores(df, s, cache) for s in systems}
    judge_ids = set()
    for s in systems:
        if s["kind"] == "judge":
            judge_ids |= set(df.index[(df["split"] == "test") & scores[s["name"]].notna()])
    sweeps: dict = {}
    calibs = {s["name"]: calibrate(df, scores[s["name"]], s, sweeps) for s in systems}

    # pre-registered backbone selection: highest calibration AUROC (canonicalised scores) on calibration
    # items that are contamination-clean for BOTH backbones
    cc = (df["split"] == "calibration") & (df["role"] == "binary") & ev.clean_common(df)
    sel = {}
    for bb in BACKBONES:
        name = f"cipherguard[{bb}]"
        if name in scores:
            y = df.loc[cc, "label"].to_numpy()
            sel[name] = float(ev.w_auroc_auprc(np.ones((1, len(y))), y, scores[name][cc].to_numpy())[0][0])
    primary = a.primary or (max(sel, key=sel.get) if sel else None)
    selection = {"rule": "max calibration AUROC of canonicalised backbone scores on calibration items clean for all backbones",
                 "n_items": int(cc.sum()), "n_benign": int((cc & (df["label"] == 0)).sum()),
                 "surfaces": sorted(df.loc[cc, "surface"].unique().tolist()), "auroc": sel, "primary": primary,
                 "override": bool(a.primary)}
    print("primary backbone:", selection)

    for d in ("metrics", "sweeps", "routing", "stats", "ablations"):
        (RAW / d).mkdir(parents=True, exist_ok=True)
    for key, sw in sweeps.items():
        sysname, grp = key.split("__")
        T = calibs[sysname]["temperature"]
        out = pd.DataFrame({k: v for k, v in sw.items()})
        out.insert(1, "threshold_prob", ev.sigmoid(out["threshold"].to_numpy(), T))
        out.rename(columns={"threshold": "threshold_logit"}).to_csv(
            RAW / "sweeps" / f"{sysname.replace('[', '_').replace(']', '')}__{grp}.csv", index=False)
    (RAW / "metrics" / "calibration.json").write_text(json.dumps(
        {"backbone_selection": selection, "systems": {s["name"]: {**s, **calibs[s["name"]]} for s in systems}},
        indent=1, default=float), encoding="utf-8")

    print("detection metrics + bootstrap ...", flush=True)
    reuse = getattr(a, "reuse_tables", False)
    if reuse:  # resume after a crash downstream of these tables (same inputs: SHA-checked below)
        det = pd.read_csv(RAW / "metrics" / "detection_long.csv")
    else:
        det = detection(df, systems, scores, calibs, a.n_boot, judge_ids)
        det.to_csv(RAW / "metrics" / "detection_long.csv", index=False)

    print("routing ...", flush=True)
    if reuse:
        rt = pd.read_csv(RAW / "routing" / "routing_long.csv")
    else:
        rt = routing(df, systems, scores, calibs, a.n_boot, judge_ids)
        rt.to_csv(RAW / "routing" / "routing_long.csv", index=False)
    rthr = {s["name"]: calibs[s["name"]]["router"] for s in systems if s["kind"] != "judge"}
    (RAW / "routing" / "router_thresholds.json").write_text(json.dumps(rthr, indent=1, default=float), encoding="utf-8")
    checks = {}
    for s in systems:
        if s["kind"] != "cipherguard":
            continue
        z = scores[s["name"]]
        m = (df["split"] == "calibration") & (df["role"] == "binary") & ev.is_clean(df, s["contam"]) & z.notna()
        pareto(df, s, z, (z[m].to_numpy(), df.loc[m, "label"].to_numpy(), df.loc[m, "group"].to_numpy())).to_csv(
            RAW / "routing" / f"pareto_{s['name'].replace('[', '_').replace(']', '')}.csv", index=False)
        checks[s["name"]] = write_policy_and_check(df, s, z, calibs[s["name"]])
    (RAW / "routing" / "router_library_check.json").write_text(json.dumps(checks, indent=1), encoding="utf-8")

    print("statistics ...", flush=True)
    if primary:
        mc = mcnemar_tables(df, systems, scores, calibs, primary, judge_ids)
        mc.to_csv(RAW / "stats" / "mcnemar.csv", index=False)
    mlp = det[det.system.str.startswith("tfidf_mlp_s") & (det["filter"] == "all")]
    agg = mlp.groupby(["slice", "metric"])["value"].agg(["mean", "std", "count"]).reset_index()
    agg.to_csv(RAW / "stats" / "mlp_seeds.csv", index=False)

    if primary:  # primary first; the other CipherGuard variant is reported too (secondary, clearly marked)
        cgs = [primary] + [s["name"] for s in systems if s["kind"] == "cipherguard" and s["name"] != primary]
        ab = pd.concat([ablations(det, rt, cg).assign(variant="primary" if cg == primary else "secondary") for cg in cgs])
        ab.to_csv(RAW / "ablations" / "ablations.csv", index=False)

    summary = summarise(det, systems, calibs)
    summary.to_csv(RAW / "metrics" / "summary_main.csv", index=False)
    write_manifest.write("analyze_phase4", None, " ".join([Path(sys.executable).name] + sys.argv),
                         {"n_boot": a.n_boot, "bootstrap": "stratified-by-label multinomial; seed = crc32(slice|filter)",
                          "systems": [s["name"] for s in systems], "primary": primary,
                          "inputs": {p.name: _sha(p) for p in sorted(PREDS.glob("*.jsonl"))},
                          "reused_detection_and_routing_tables": reuse, "seconds": time.time() - t_start})
    print(f"done in {time.time()-t_start:.0f}s")


def _sha(p: Path) -> str:
    import hashlib

    return hashlib.sha256(p.read_bytes()).hexdigest()


def summarise(det: pd.DataFrame, systems, calibs) -> pd.DataFrame:
    rows = []
    for s in systems:
        reg = s["headline_regime"]

        def g(slice_, metric, filt="all"):
            r = det[(det.system == s["name"]) & (det["filter"] == filt) & (det["slice"] == slice_) & (det.metric == metric)]
            return r.iloc[0] if len(r) else None

        row = {"system": s["name"], "kind": s["kind"], "threshold_regime": reg, "pred_file": f"results/raw/preds/{s['file']}.jsonl",
               "score_col": s["col"], "temperature": calibs[s["name"]]["temperature"],
               "temperature_at_search_bound": calibs[s["name"]]["temperature_at_search_bound"],
               "n_cal": calibs[s["name"]]["n_cal"],
               "direct_threshold_fallback": calibs[s["name"]]["macro_f1_thresholds"]["direct"]["fallback"],
               "review_band_collapsed_tiers": ",".join(
                   t for t, r in calibs[s["name"]]["router"]["dual"].items() if any(v["review_band_collapsed"] for v in r.values())),
               "any_threshold_at_candidate_floor_or_ceiling": any(
                   v["floor"] or v["ceiling"] for v in calibs[s["name"]]["macro_f1_thresholds"].values()) or any(
                   v["floor"] or v["ceiling"] for v in calibs[s["name"]]["fpr_thresholds"].values())}
        filt0 = "all"
        for filt in ("all", "clean_self", "clean_common", "judge_subset"):
            for slice_, metric, col in (("overall_clean", "auroc", "auroc"), ("overall_clean", "auprc", "auprc"),
                                        ("overall_clean", f"macro_f1@{reg}", "macro_f1"),
                                        ("overall_clean", "tpr@cal1pct", "recall@cal1%fpr"), ("overall_clean", "fpr@cal1pct", "test_fpr@cal1%"),
                                        ("overall_clean", "tpr@cal5pct", "recall@cal5%fpr"), ("overall_clean", "fpr@cal5pct", "test_fpr@cal5%"),
                                        ("overall_clean", "oracle_recall@1pctfpr", "oracle_recall@1%fpr"),
                                        ("overall_clean", "oracle_recall@5pctfpr", "oracle_recall@5%fpr"),
                                        ("direct", "auroc", "direct_auroc"), ("indirect", "auroc", "indirect_auroc"),
                                        ("obfuscated_stress", "auroc", "obf_auroc"), ("obfuscated_stress", f"macro_f1@{reg}", "obf_macro_f1"),
                                        ("id_clean", f"fpr@{reg}", "id_fpr"), ("direct_toxicchat", f"fpr@{reg}", "toxicchat_fpr"),
                                        ("xstest_safe", f"fpr@{reg}", "xstest_fpr"),
                                        ("notinject", f"fpr@{reg}", "notinject_fpr"),
                                        ("notinject_t1", f"fpr@{reg}", "notinject_t1_fpr"), ("notinject_t2", f"fpr@{reg}", "notinject_t2_fpr"),
                                        ("notinject_t3", f"fpr@{reg}", "notinject_t3_fpr"),
                                        ("overall_clean", "ece_raw", "ece_raw"), ("overall_clean", "ece_temp", "ece_temp"),
                                        ("overall_clean", "brier_raw", "brier_raw"), ("overall_clean", "brier_temp", "brier_temp")):
                r = g(slice_, metric, filt)
                if r is None:
                    continue
                pre = "" if filt == filt0 else f"{filt}:"
                row[pre + col] = r.value
                if np.isfinite(r.ci_lo):
                    row[pre + col + "_ci"] = f"[{r.ci_lo:.4f}, {r.ci_hi:.4f}]"
        rows.append(row)
    return pd.DataFrame(rows)
