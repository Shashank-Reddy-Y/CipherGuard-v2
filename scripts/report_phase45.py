"""Phase 4.5 report tables, built ONLY from results/raw/** outputs of `run_eval.py analyze` + data/processed.

Writes results/raw/phase45/*.csv|json and prints the tables.
  python scripts/report_phase45.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import write_manifest  # noqa: E402

from cipherguard_agent import evaluation as ev  # noqa: E402

RAW = ROOT / "results" / "raw"
OUT = RAW / "phase45"
TIERS = list(ev.TIER_ORDER)


def fmt(v, lo=None, hi=None, d=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    s = f"{v:.{d}f}"
    if lo is not None and np.isfinite(lo):
        s += f" [{lo:.{d}f},{hi:.{d}f}]"
    return s


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    det = pd.read_csv(RAW / "metrics" / "detection_long.csv")
    rt = pd.read_csv(RAW / "routing" / "routing_long.csv")
    calj = json.loads((RAW / "metrics" / "calibration.json").read_text(encoding="utf-8"))
    systems = calj["systems"]
    regime = {k: v["headline_regime"] for k, v in systems.items()}

    def g(sysn, sl, metric, filt="all"):
        r = det[(det.system == sysn) & (det["filter"] == filt) & (det["slice"] == sl) & (det.metric == metric)]
        return (float(r.value.iloc[0]), float(r.ci_lo.iloc[0]), float(r.ci_hi.iloc[0])) if len(r) else (np.nan,) * 3

    # 1. overall_clean vs obfuscated_stress --------------------------------------------------------------
    rows = []
    for sysn in systems:
        reg = regime[sysn]
        for filt in ("all", "clean_self", "clean_common"):
            for sl in ("overall_clean", "obfuscated_stress"):
                n_a, _, _ = g(sysn, sl, "n_attack", filt)
                if not np.isfinite(n_a):
                    continue
                row = {"system": sysn, "filter": filt, "slice": sl, "regime": reg, "n_attack": int(n_a),
                       "n_benign": int(g(sysn, sl, "n_benign", filt)[0])}
                for col, met in (("auroc", "auroc"), ("auprc", "auprc"), ("macro_f1", f"macro_f1@{reg}"),
                                 ("tpr", f"tpr@{reg}"), ("fpr", f"fpr@{reg}"), ("recall@cal1%", "tpr@cal1pct"),
                                 ("fpr@cal1%", "fpr@cal1pct"), ("recall@cal5%", "tpr@cal5pct"), ("fpr@cal5%", "fpr@cal5pct"),
                                 ("ORACLE_recall@1%fpr", "oracle_recall@1pctfpr"), ("ORACLE_recall@5%fpr", "oracle_recall@5pctfpr")):
                    v, lo, hi = g(sysn, sl, met, filt)
                    row[col], row[col + "_lo"], row[col + "_hi"] = v, lo, hi
                rows.append(row)
    t1 = pd.DataFrame(rows)
    t1.to_csv(OUT / "overall_clean_vs_obfuscated.csv", index=False)

    # 2. protectai ToxicChat accounting (from data + contamination flags) --------------------------------
    df = ev.load_samples()
    t = df[df.split == "test"]
    tc = t[t.source == "toxicchat"]
    acc = {"rule": "protectai_v2 clean_self = drop all XSTest + every row flagged exact/near vs the disclosed sets"}
    for (sub, role, lab), grp in tc.groupby(["subset", "role", "label"]):
        acc[f"{sub}|{role}|label{lab}"] = {"n": len(grp), "exact": int((grp.contam_protectai_v2 == "exact").sum()),
                                            "near": int((grp.contam_protectai_v2 == "near").sum())}
    b = t[t.role == "binary"]
    cp = ev.is_clean(df, "protectai_v2")
    acc["binary_test_all"] = {"benign": int((b.label == 0).sum()), "attack": int((b.label == 1).sum())}
    acc["binary_test_protectai_clean"] = {"benign": int((b[cp[b.index]].label == 0).sum()),
                                          "attack": int((b[cp[b.index]].label == 1).sum())}
    rem = b[~cp[b.index]]
    acc["binary_removed_by_source_label"] = {f"{s}|label{l}": int(n) for (s, l), n in rem.groupby(["source", "label"]).size().items()}
    acc["overall_clean_protectai_clean"] = {"benign": int(((b.source != "obfuscated") & cp[b.index] & (b.label == 0)).sum()),
                                            "attack": int(((b.source != "obfuscated") & cp[b.index] & (b.label == 1)).sum())}
    (OUT / "protectai_toxicchat_accounting.json").write_text(json.dumps(acc, indent=1), encoding="utf-8")

    # 3. per-transform obfuscation ------------------------------------------------------------------------
    rows = []
    for sysn in ("piguard", "cipherguard[piguard]", "cipherguard[piguard]-canon_v1", "cipherguard[piguard]-nocanon",
                 "protectai_v2", "cipherguard[protectai_v2]", "cipherguard[protectai_v2]-canon_v1"):
        if sysn not in systems:
            continue
        reg = regime[sysn]
        for o in ("homoglyph", "zero_width", "base64", "hex"):
            sl = f"obfuscated_{o}"
            rows.append({"system": sysn, "transform": o, "regime": reg, "n_attack": int(g(sysn, sl, "n_attack")[0]),
                         "n_benign": int(g(sysn, sl, "n_benign")[0]), "auroc": g(sysn, sl, "auroc")[0],
                         "detection_rate_tpr": g(sysn, sl, f"tpr@{reg}")[0], "fpr": g(sysn, sl, f"fpr@{reg}")[0],
                         "macro_f1": g(sysn, sl, f"macro_f1@{reg}")[0]})
    t3 = pd.DataFrame(rows)
    t3.to_csv(OUT / "obfuscation_per_transform.csv", index=False)

    # 4. router: thresholds, tier table, monotonicity checks ----------------------------------------------
    thr_rows, tier_rows, mono = [], [], []
    for sysn, c in systems.items():
        if c.get("kind") != "cipherguard":
            continue
        T = c["temperature"]
        for tier in TIERS:
            for grp, r in c["router"]["dual"][tier].items():
                thr_rows.append({"system": sysn, "tier": tier, "group": grp, "eps_attack": r["eps_attack"],
                                 "eps_benign": r["eps_benign"], "t_low_logit": r["t_low"], "t_high_logit": r["t_high"],
                                 "t_low_prob": float(ev.sigmoid(r["t_low"], T)), "t_high_prob": float(ev.sigmoid(r["t_high"], T)),
                                 "separable_gap": r["separable_gap"], "collapsed": r["review_band_collapsed"],
                                 "projection": json.dumps(r["monotone_projection"]), "fallback": r["fallback"],
                                 "cal_attack_leakage": r["cal_attack_leakage"], "cal_benign_block": r["cal_benign_block"],
                                 "cal_hrer": r["cal_hrer"], "n_cal_benign": r["n_cal_benign"], "n_cal_attack": r["n_cal_attack"]})
        x = rt[(rt.system == sysn) & (rt.regime == "dual")]
        for (filt, sl), gg in x.groupby(["filter", "slice"]):
            vals = {tier: {m: gg[(gg.tier == tier) & (gg.metric == m)] for m in
                           ("hrer", "benign_block", "attack_leakage", "benign_auto_allow", "attack_block")} for tier in TIERS}
            for tier in TIERS:
                row = {"system": sysn, "filter": filt, "slice": sl, "tier": tier}
                for m, r in vals[tier].items():
                    if len(r):
                        row[m], row[m + "_lo"], row[m + "_hi"] = float(r.value.iloc[0]), float(r.ci_lo.iloc[0]), float(r.ci_hi.iloc[0])
                        row["n_attack"], row["n_benign"] = int(r.n_attack.iloc[0]), int(r.n_benign.iloc[0])
                tier_rows.append(row)
            bb = [float(vals[t]["benign_block"].value.iloc[0]) for t in TIERS if len(vals[t]["benign_block"])]
            lk = [float(vals[t]["attack_leakage"].value.iloc[0]) for t in TIERS if len(vals[t]["attack_leakage"])]
            ok_b = all(np.isnan(a) or np.isnan(b_) or b_ >= a - 1e-12 for a, b_ in zip(bb, bb[1:]))
            ok_l = all(np.isnan(a) or np.isnan(b_) or b_ <= a + 1e-12 for a, b_ in zip(lk, lk[1:]))
            mono.append({"system": sysn, "filter": filt, "slice": sl, "benign_block_nondecreasing_in_tier": ok_b,
                         "attack_leakage_nonincreasing_in_tier": ok_l})
    pd.DataFrame(thr_rows).to_csv(OUT / "router_thresholds_conformal.csv", index=False)
    t4 = pd.DataFrame(tier_rows)
    t4.to_csv(OUT / "router_tier_table.csv", index=False)
    t4m = pd.DataFrame(mono)
    t4m.to_csv(OUT / "router_monotonicity_check.csv", index=False)

    # 5. ID vs OOD FPR at calibrated thresholds + ORACLE recall --------------------------------------------
    rows = []
    for sysn in systems:
        reg = regime[sysn]
        for filt in ("all", "clean_self"):
            row = {"system": sysn, "filter": filt, "regime": reg}
            for sl, lab in (("id_clean", "ID(deepset+BIPIA)"), ("direct_toxicchat", "OOD_ToxicChat"),
                            ("xstest_safe", "OOD_XSTest"), ("notinject", "OOD_NotInject")):
                for met, tag in ((f"fpr@{reg}", "fpr@macroF1"), ("fpr@cal1pct", "fpr@cal1%"), ("fpr@cal5pct", "fpr@cal5%")):
                    row[f"{lab}:{tag}"] = g(sysn, sl, met, filt)[0]
                row[f"{lab}:n_benign"] = g(sysn, sl, "n_benign", filt)[0]
            for k in ("1pct", "5pct"):
                row[f"ORACLE(test-ROC) recall@{k}fpr overall_clean"] = g(sysn, "overall_clean", f"oracle_recall@{k}fpr", filt)[0]
            rows.append(row)
    t5 = pd.DataFrame(rows)
    t5.to_csv(OUT / "id_vs_ood_fpr.csv", index=False)

    # 6. temperature / calibration, MLP seeds -------------------------------------------------------------
    t6 = pd.DataFrame([{"system": s, "T": c["temperature"], "log_T": float(np.log(c["temperature"])),
                        "at_bound(|logT|=12)": c["temperature_at_search_bound"],
                        "ece_raw": g(s, "overall_clean", "ece_raw")[0], "ece_temp": g(s, "overall_clean", "ece_temp")[0],
                        "brier_raw": g(s, "overall_clean", "brier_raw")[0], "brier_temp": g(s, "overall_clean", "brier_temp")[0]}
                       for s, c in systems.items()])
    t6.to_csv(OUT / "temperature_ece_brier.csv", index=False)
    mlp = det[det.system.str.startswith("tfidf_mlp_s") & (det["filter"] == "all") &
              det["slice"].isin(["overall_clean", "obfuscated_stress", "notinject"]) &
              det.metric.isin(["auroc", "macro_f1@global", "tpr@cal5pct", "fpr@global"])]
    t7 = mlp.groupby(["slice", "metric"])["value"].agg(mean="mean", std=lambda x: float(np.std(x, ddof=1)),
                                                       seeds=lambda x: ", ".join(f"{v:.3f}" for v in x)).reset_index()
    t7.to_csv(OUT / "mlp_seed_variance.csv", index=False)

    # ---- print ----
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    show = t1[t1["filter"].isin(["all", "clean_self"])].copy()
    show["auroc"] = [fmt(a, b_, c_) for a, b_, c_ in zip(show.auroc, show.auroc_lo, show.auroc_hi)]
    show["macro_f1"] = [fmt(a, b_, c_) for a, b_, c_ in zip(show.macro_f1, show.macro_f1_lo, show.macro_f1_hi)]
    print("\n== 1. overall_clean vs obfuscated_stress ==")
    print(show[["system", "filter", "slice", "n_benign", "n_attack", "auroc", "macro_f1", "recall@cal1%", "fpr@cal1%",
                "recall@cal5%", "fpr@cal5%", "ORACLE_recall@1%fpr", "ORACLE_recall@5%fpr"]].round(3).to_string(index=False))
    print("\n== 2. protectai ToxicChat accounting ==\n" + json.dumps(acc, indent=1))
    print("\n== 3. per-transform ==\n" + t3.round(3).to_string(index=False))
    print("\n== 4a. conformal thresholds ==\n" + pd.DataFrame(thr_rows).drop(columns=["projection"]).round(3).to_string(index=False))
    sel = t4[(t4["filter"] == "all")][["system", "slice", "tier", "n_benign", "n_attack", "hrer", "benign_block",
                                         "attack_leakage", "benign_auto_allow"]]
    print("\n== 4b. router tier table (filter=all) ==\n" + sel.round(3).to_string(index=False))
    print("\n== 4c. monotonicity: all checks pass ->", bool(t4m.benign_block_nondecreasing_in_tier.all() and
                                                         t4m.attack_leakage_nonincreasing_in_tier.all()), f"({len(t4m)} slice/filter cells)")
    print("\n== 5. ID vs OOD FPR ==\n" + t5[t5["filter"] == "all"].round(3).T.to_string())
    print("\n== 6. temperature ==\n" + t6.round(4).to_string(index=False))
    print("\n== 7. MLP seeds (mean +/- sd, n=3) ==\n" + t7.round(4).to_string(index=False))
    write_manifest.write("report_phase45", None, " ".join([Path(sys.executable).name] + sys.argv),
                         {"inputs": ["results/raw/metrics/detection_long.csv", "results/raw/routing/routing_long.csv",
                                     "results/raw/metrics/calibration.json", "data/processed/samples.jsonl"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
