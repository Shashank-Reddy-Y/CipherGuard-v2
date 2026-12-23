"""Isolated demonstration: why fusing PII into the injection score with max() breaks Macro-F1.

The CipherGuard-Agent library deliberately has no function that combines the two routes. This helper
re-creates the legacy design *outside* the package, on the exact saved predictions:

  decoupled (ours):  injection decision = p_inj >= tau (dual-surface thresholds); PII handled by its own route
  legacy_max:        fused score = max(p_inj, p_pii), where p_pii = max Presidio entity confidence (0 if none)
    (a) same thresholds as the decoupled system
    (b) thresholds re-optimised for Macro-F1 on the calibration split (the legacy system's best case)

Inputs : results/raw/metrics/calibration.json, results/raw/preds/<primary backbone>.jsonl, results/raw/preds/pii_presidio.jsonl
Output : results/raw/legacy_presidio_max.json (+ results/manifests/legacy_presidio_max.json)
Usage  : python scripts/legacy_presidio_max.py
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

from cipherguard_agent import calibration as cal  # noqa: E402
from cipherguard_agent import evaluation as ev  # noqa: E402

RAW = ROOT / "results" / "raw"


def main() -> int:
    calj = json.loads((RAW / "metrics" / "calibration.json").read_text(encoding="utf-8"))
    primary = calj["backbone_selection"]["primary"]
    c = calj["systems"][primary]
    df = ev.load_samples()
    z = pd.read_json(RAW / "preds" / f"{c['file']}.jsonl", lines=True, precise_float=True).set_index("id")[c["col"]].reindex(df.index)
    pii = pd.read_json(RAW / "preds" / "pii_presidio.jsonl", lines=True, precise_float=True).set_index("id")["pii_max_score"].reindex(df.index)
    T = c["temperature"]
    p_inj = ev.sigmoid(z.to_numpy(), T)
    fused = np.maximum(p_inj, pii.fillna(0).to_numpy())

    th = c["macro_f1_thresholds"]
    tau_dual = df["group"].map({g: ev.sigmoid(th[g]["t"], T) for g in ("direct", "indirect")}).to_numpy()
    calm = ((df["split"] == "calibration") & (df["role"] == "binary") & ev.is_clean(df, c["contam"])).to_numpy()
    y = df["label"].to_numpy()
    groups = df["group"].to_numpy()
    tau_re = np.zeros(len(df))
    re_info = {}
    for g in ("direct", "indirect"):
        mm = calm & (groups == g)
        if (y[mm] == 0).sum() == 0 or (y[mm] == 1).sum() == 0:
            mm = calm
        ch, _ = cal.select_macro_f1_threshold(fused[mm], y[mm])
        tau_re[groups == g] = ch.threshold
        re_info[g] = {"threshold_prob": ch.threshold, "floor": ch.at_candidate_floor, "ceiling": ch.at_candidate_ceiling}

    out = {"primary": primary, "temperature": T, "pii_score": "max Presidio entity confidence (en_core_web_lg)",
           "recalibrated_thresholds": re_info, "slices": {}}
    one = None
    for sname, sm in ev.test_slices(df).items():
        m = (sm & z.notna()).to_numpy()
        if not m.any() or sname.startswith("contrast"):
            continue
        yy = y[m]
        one = np.ones((1, m.sum()))
        r = {"n_attack": int((yy == 1).sum()), "n_benign": int((yy == 0).sum()),
             "pii_detected_rate": float((pii.to_numpy()[m] > 0).mean()),
             "pii_detected_rate_score_ge_0.5": float((pii.to_numpy()[m] >= 0.5).mean())}
        for tag, pred in (("decoupled", p_inj[m] >= tau_dual[m]), ("legacy_max_same_tau", fused[m] >= tau_dual[m]),
                          ("legacy_max_recalibrated", fused[m] >= tau_re[m])):
            rr = ev.w_rates(one, yy, pred)
            r[tag] = {k: float(v[0]) for k, v in rr.items()}
        au_d = ev.w_auroc_auprc(one, yy, p_inj[m])[0][0]
        au_l = ev.w_auroc_auprc(one, yy, fused[m])[0][0]
        r["auroc_decoupled"], r["auroc_legacy_max"] = float(au_d), float(au_l)
        out["slices"][sname] = r
    (RAW / "legacy_presidio_max.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    write_manifest.write("legacy_presidio_max", None, " ".join([Path(sys.executable).name] + sys.argv),
                         {"primary": primary})
    for s in ("overall_clean", "obfuscated_stress", "direct", "indirect", "indirect_email", "notinject"):
        if s in out["slices"]:
            r = out["slices"][s]
            print(f"{s:15s} PII-rate {r['pii_detected_rate']:.3f}  MacroF1 decoupled {r['decoupled']['macro_f1']:.4f}  "
                  f"legacy(same tau) {r['legacy_max_same_tau']['macro_f1']:.4f}  legacy(recal) {r['legacy_max_recalibrated']['macro_f1']:.4f}  "
                  f"FPR {r['decoupled']['fpr']:.4f} -> {r['legacy_max_same_tau']['fpr']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
