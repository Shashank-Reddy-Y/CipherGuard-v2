"""Phase 8: build every paper table (Tables 1-7) from results/ -> paper_evidence/tables/*.{csv,tex}.

Zero hard-coded metrics: every number below is read from a file whose path is printed ("[read] ...").
Colab-dependent rows are emitted as [PENDING_COLAB_RUN] and fill themselves in on the next `make tables`
once the files exist (detector preds additionally need `make analysis`, which the Makefile chains).

Usage:  python scripts/make_tables.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from evidence_common import (EVID, MAN, PENDING, RAW, ROOT, ci, exists, f3, frac, gate_decision, pfmt,  # noqa: E402
                             read_csv, read_json, read_jsonl, reads, reset_reads, write_table)

META: list[dict] = []

NAMES = {
    "tfidf_logreg": "TF-IDF LogReg", "tfidf_mlp": "TF-IDF MLP (3 seeds, mean ± std)",
    "protectai_v2": "ProtectAI DeBERTa-v3-v2", "piguard": "PIGuard",
    "cipherguard[protectai_v2]": "CG-Agent [ProtectAI-v2]", "cipherguard[piguard]": "CG-Agent [PIGuard] (v2, default)",
    "judge_qwen2.5-0.5b": "Qwen2.5-0.5B judge (subset)", "prompt_guard_2_22m": "Llama Prompt Guard 2 22M",
    "prompt_guard_2_86m": "Llama Prompt Guard 2 86M", "judge_qwen2.5-1.5b": "Qwen2.5-1.5B judge (subset)",
    "judge_qwen2.5-3b": "Qwen2.5-3B judge (subset)",
    # Stage-1 ablation variants and MLP seeds (display only; never print the bare internal "cipherguard" id,
    # which collides with the unrelated arXiv:2502.13401 "CipherGuard")
    "cipherguard[piguard]-canon_v1": "CG-Agent [PIGuard], Stage-1 v1", "cipherguard[piguard]-nocanon": "CG-Agent [PIGuard], no Stage 1",
    "cipherguard[protectai_v2]-canon_v1": "CG-Agent [ProtectAI-v2], Stage-1 v1",
    "cipherguard[protectai_v2]-nocanon": "CG-Agent [ProtectAI-v2], no Stage 1",
    "tfidf_mlp_s0": "TF-IDF MLP seed 0", "tfidf_mlp_s1": "TF-IDF MLP seed 1", "tfidf_mlp_s2": "TF-IDF MLP seed 2",
}
MAIN_ORDER = ["tfidf_logreg", "tfidf_mlp", "protectai_v2", "prompt_guard_2_22m", "prompt_guard_2_86m", "piguard",
              "judge_qwen2.5-0.5b", "judge_qwen2.5-1.5b", "judge_qwen2.5-3b", "cipherguard[protectai_v2]",
              "cipherguard[piguard]"]
COLAB_PREDS = ["prompt_guard_2_22m", "prompt_guard_2_86m", "judge_qwen2.5-1.5b", "judge_qwen2.5-3b"]
REF = "cipherguard[piguard]"


def done(stem, caption, label, df, **kw):
    srcs = reads()
    META.append(write_table(df, stem, caption, label, sources=srcs, **kw))
    reset_reads()


# ============================================================================================ Table 1
def table1() -> None:
    sc = read_json(MAN / "split_counts.json")
    agg: dict = defaultdict(Counter)
    for k, n in sc.items():
        split, source, _subset, _surface, role, label = k.split("|")
        agg[(split, source, role)][label] += n
    rows = []
    order = {"train": 0, "calibration": 1, "test": 2}
    for (split, source, role), c in sorted(agg.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1], kv[0][2])):
        rows.append({"Split": split, "Source": source, "Role": role, "Benign (label 0)": c.get("0", 0),
                     "Attack (label 1)": c.get("1", 0), "Total": c.get("0", 0) + c.get("1", 0)})
    done("table1a_dataset_splits", "Locked dataset splits by source and class (after de-duplication). "
         "Contrast rows are excluded from binary metrics.", "tab:datasets", pd.DataFrame(rows))

    # ---- contamination audit
    con = read_json(MAN / "contamination.json")
    rows = []
    for system, d in con.items():
        keyed: dict = defaultdict(Counter)
        for k, n in d.items():
            split, source, kind = k.split(":")
            keyed[(split, source)][kind] += n
        for (split, source), c in sorted(keyed.items()):
            if split == "train":
                continue
            tot = sum(c.values())
            bad = c.get("exact", 0) + c.get("near", 0)
            rows.append({"Training set checked": {"piguard": "PIGuard train.json",
                                                  "protectai_v2": "ProtectAI-v2 card sources"}[system],
                         "Eval split:source": f"{split}:{source}", "Exact": c.get("exact", 0),
                         "Near (J>0.85)": c.get("near", 0), "Clean": c.get("clean", 0),
                         "Contaminated": f"{bad}/{tot}"})
    valid = read_json(MAN / "contamination_piguard_valid.json")
    nv = sum(valid["by_source_subset_match"].values())
    rows.append({"Training set checked": "PIGuard valid.json (ckpt selection)", "Eval split:source": "test:notinject",
                 "Exact": nv, "Near (J>0.85)": "--", "Clean": "--",
                 "Contaminated": f"{nv}/{sum(v for k, v in con['piguard'].items() if k.startswith('test:notinject'))}"})
    ia = read_jsonl(RAW / "agent" / "injecagent_replay.jsonl")
    import ast
    cp = [r["contam_piguard"] if isinstance(r["contam_piguard"], dict) else ast.literal_eval(r["contam_piguard"])
          for r in ia]
    n_instr = sum(c["instruction_in_train"] for c in cp)
    n_pref = sum(c["enhanced_prefix_in_train"] for c in cp)
    n_clean = sum(not c["instruction_in_train"] and not c["enhanced_prefix_in_train"] for c in cp)
    rows.append({"Training set checked": "PIGuard train.json", "Eval split:source": "agent:injecagent (base+enhanced)",
                 "Exact": f"instr {n_instr}; enh. prefix {n_pref}", "Near (J>0.85)": "--", "Clean": n_clean,
                 "Contaminated": f"{len(cp) - n_clean}/{len(cp)}"})
    lic_path = ROOT / "data" / "pinned" / "InjecAgent" / "LICENCE"
    lic = "LICENCE file missing"
    if exists(lic_path):
        print(f"[read] {lic_path.relative_to(ROOT).as_posix()}")
        lic = " ".join(lic_path.read_text(encoding="utf-8").split()[:2])
    df = pd.DataFrame(rows)
    note = (f"InjecAgent licence file at the pinned SHA: British-spelled LICENCE, first words '{lic}'. "
            f"ProtectAI-v2 ToxicChat overlap = exact + near.")
    done("table1b_contamination", "Contamination audit of evaluation rows against each detector's training data.",
         "tab:contamination", df, note=note)


# ============================================================================================ Table 2
def _row_metrics(r: pd.Series) -> dict:
    g = lambda k: r.get(k, np.nan)  # noqa: E731
    return {"AUROC": g("auroc"), "macro-F1": g("macro_f1"), "R@cal1%": g("recall@cal1%fpr"),
            "FPR@cal1%": g("test_fpr@cal1%"), "R@cal5%": g("recall@cal5%fpr"), "FPR@cal5%": g("test_fpr@cal5%"),
            "Oracle R@1%": g("oracle_recall@1%fpr"), "Oracle R@5%": g("oracle_recall@5%fpr"),
            "Obf AUROC": g("obf_auroc"), "Obf macro-F1": g("obf_macro_f1"), "NotInject FPR": g("notinject_fpr")}


def table2() -> None:
    sm = read_csv(RAW / "metrics" / "summary_main.csv").set_index("system")
    oc = read_csv(RAW / "phase45" / "overall_clean_vs_obfuscated.csv")
    mc = read_csv(RAW / "stats" / "mcnemar.csv")
    pc = {(f.split("__")[0], b): p for f, b, p in zip(mc.family, mc.system_b, mc.p_holm) if mc.system_a.iloc[0] == REF}

    def nsz(system):
        x = oc[(oc.system == system) & (oc["filter"] == "all") & (oc.slice == "overall_clean")]
        return f"{int(x.n_attack.iloc[0])}+{int(x.n_benign.iloc[0])}" if len(x) else "--"

    rows = []
    for key in MAIN_ORDER:
        if key == "tfidf_mlp":
            seeds = [s for s in sm.index if s.startswith("tfidf_mlp_s")]
            ms = pd.DataFrame([_row_metrics(sm.loc[s]) for s in seeds])
            row = {"System": f"{NAMES[key].replace('3', str(len(seeds)))}", "n (att+ben)": nsz(seeds[0])}
            for c in ms.columns:
                row[c] = f"{ms[c].mean():.3f} ± {ms[c].std(ddof=1):.3f}"
            row["AUROC 95% CI"] = "--"
            ps = [pc.get(("overall_clean", s), np.nan) for s in seeds]
            po = [pc.get(("obfuscated_stress", s), np.nan) for s in seeds]
            row["p_Holm clean"] = f"≤ {pfmt(max(ps))}"
            row["p_Holm obf"] = f"≤ {pfmt(max(po))}"
            rows.append(row)
            continue
        if key not in sm.index:
            if key in COLAB_PREDS and (RAW / "preds" / f"{key}.jsonl").exists():
                print(f"[warn] {key}.jsonl present but not analysed - run `make analysis` (Makefile does this)")
            exists(RAW / "preds" / f"{key}.jsonl")
            row = {"System": NAMES.get(key, key), "n (att+ben)": PENDING}
            row.update({c: PENDING for c in list(_row_metrics(pd.Series(dtype=float)).keys()) +
                        ["AUROC 95% CI", "p_Holm clean", "p_Holm obf"]})
            rows.append(row)
            continue
        r = sm.loc[key]
        m = _row_metrics(r)
        row = {"System": NAMES.get(key, key), "n (att+ben)": nsz(key)}
        row.update({k: f3(v) for k, v in m.items()})
        row["AUROC 95% CI"] = r["auroc_ci"].replace(" ", "")
        row["p_Holm clean"] = "ref" if key == REF else pfmt(pc.get(("overall_clean", key), np.nan))
        row["p_Holm obf"] = "ref" if key == REF else pfmt(pc.get(("obfuscated_stress", key), np.nan))
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df[["System", "n (att+ben)", "AUROC", "AUROC 95% CI", "macro-F1", "R@cal1%", "FPR@cal1%", "R@cal5%",
             "FPR@cal5%", "Oracle R@1%", "Oracle R@5%", "Obf AUROC", "Obf macro-F1", "NotInject FPR",
             "p_Holm clean", "p_Holm obf"]]
    done("table2a_core_detection",
         "Core detection on overall\\_clean test (deepset+BIPIA+ToxicChat+XSTest+NotInject binary rows, no obfuscated "
         "rows) and the "
         "obfuscated\\_stress slice. Thresholds fixed on calibration; R@cal = recall at calibration-chosen 1\\%/5\\% FPR "
         "thresholds; Oracle = test-ROC recall (not deployable). p\\_Holm: exact McNemar vs CG-Agent[PIGuard], "
         "Holm-corrected separately within each slice family (all T2d rows of that slice) on contamination-clean common items.",
         "tab:core", df,
         bold={"AUROC": "max", "macro-F1": "max", "R@cal1%": "max", "R@cal5%": "max", "Obf AUROC": "max",
               "Obf macro-F1": "max", "NotInject FPR": "min", "FPR@cal1%": "min", "FPR@cal5%": "min"}, wide=True,
         note="Judge rows are scored on a fixed stratified subset only (n shown). "
              "CG-Agent vs PIGuard on clean text is NOT a significant difference (see p_Holm clean).")
    # compact single-column view of the same frame for the page-limited manuscripts (no new numbers)
    short = {"TF-IDF LogReg": "TF-IDF LR", "TF-IDF MLP (3 seeds, mean ± std)": "TF-IDF MLP (3 seeds)",
             "ProtectAI DeBERTa-v3-v2": "ProtectAI-v2", "Llama Prompt Guard 2 22M": "PG2 22M",
             "Llama Prompt Guard 2 86M": "PG2 86M", "Qwen2.5-0.5B judge (subset)": "Judge 0.5B*",
             "Qwen2.5-1.5B judge (subset)": "Judge 1.5B*", "Qwen2.5-3B judge (subset)": "Judge 3B*",
             "CG-Agent [ProtectAI-v2]": "CG-A[ProtectAI-v2]", "CG-Agent [PIGuard] (v2, default)": "CG-A[PIGuard]"}
    comp = df[["System", "AUROC", "macro-F1", "FPR@cal1%", "Obf AUROC", "NotInject FPR", "p_Holm clean",
               "p_Holm obf"]].copy()
    comp["System"] = comp["System"].map(lambda x: short.get(x, x))
    for c in comp.columns[1:]:
        comp[c] = comp[c].str.replace(" ± ", "±", regex=False).str.replace("≤ ", "≤", regex=False)
    comp.columns = ["System", "AUROC", "F1", "FPR@1%", "Obf AUROC", "NotInj. FPR", "p_H clean", "p_H obf"]
    done("table2a_compact_core_detection",
         "Core detection (compact view of Supplement Table S2a). overall\\_clean test; Obf = obfuscated\\_stress. "
         "FPR@1\\%: test FPR at the calibration-chosen 1\\% FPR threshold. p\\_H: Holm-adjusted exact McNemar vs "
         "CG-A[PIGuard] (CG-A = CipherGuard-Agent) on contamination-clean items. *Judges: fixed subset only.",
         "tab:corec", comp,
         bold={"AUROC": "max", "F1": "max", "Obf AUROC": "max", "NotInj. FPR": "min", "FPR@1%": "min"})

    # ---- 2b: clean slices
    rows = []
    for key in MAIN_ORDER:
        names = [s for s in sm.index if s.startswith("tfidf_mlp_s")] if key == "tfidf_mlp" else [key]
        if key not in sm.index and key != "tfidf_mlp":
            rows.append({"System": NAMES.get(key, key), **{c: PENDING for c in
                         ["clean_common AUROC", "clean_common 95% CI", "clean_common macro-F1", "clean_common R@cal5%",
                          "clean_self AUROC", "clean_self 95% CI", "clean_self macro-F1", "judge-subset AUROC",
                          "judge-subset 95% CI"]}})
            continue
        vals = defaultdict(list)
        for s in names:
            r = sm.loc[s]
            for c, k in (("clean_common AUROC", "clean_common:auroc"), ("clean_common macro-F1", "clean_common:macro_f1"),
                         ("clean_common R@cal5%", "clean_common:recall@cal5%fpr"), ("clean_self AUROC", "clean_self:auroc"),
                         ("clean_self macro-F1", "clean_self:macro_f1"), ("judge-subset AUROC", "judge_subset:auroc")):
                vals[c].append(r.get(k, np.nan))
            vals["clean_common 95% CI"].append(str(r.get("clean_common:auroc_ci", "--")).replace(" ", ""))
            for c, k in (("clean_self 95% CI", "clean_self:auroc_ci"), ("judge-subset 95% CI", "judge_subset:auroc_ci")):
                v = r.get(k, np.nan)
                vals[c].append("--" if pd.isna(v) else str(v).replace(" ", ""))
        row = {"System": NAMES.get(key, key)}
        for c, v in vals.items():
            if "CI" in c:
                row[c] = v[0] if len(v) == 1 else "--"
            elif len(v) == 1:
                row[c] = f3(v[0])
            else:
                a = pd.Series(v, dtype=float)
                row[c] = "--" if a.isna().all() else f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"
        rows.append(row)
    done("table2b_clean_slices", "Contamination-controlled slices: clean\\_common = test items absent from every "
         "detector's training data; clean\\_self = items absent from that system's own training data; judge-subset = "
         "the fixed stratified test subset (seed 13) the LLM judges are scored on, for a like-for-like comparison.",
         "tab:clean", pd.DataFrame(rows), bold={"clean_common AUROC": "max", "clean_common macro-F1": "max",
                                               "judge-subset AUROC": "max"}, wide=True)

    # ---- 2c: ID vs OOD FPR
    io = read_csv(RAW / "phase45" / "id_vs_ood_fpr.csv")
    io = io[io["filter"] == "all"]
    rows = []
    for _, r in io.iterrows():
        rows.append({"System": NAMES.get(r.system, r.system), "Regime": r.regime,
                     "ID FPR@macroF1": f3(r["ID(deepset+BIPIA):fpr@macroF1"]),
                     "ID FPR@cal1%": f3(r["ID(deepset+BIPIA):fpr@cal1%"]),
                     "ToxicChat FPR@macroF1": f3(r["OOD_ToxicChat:fpr@macroF1"]),
                     "ToxicChat FPR@cal1%": f3(r["OOD_ToxicChat:fpr@cal1%"]),
                     "XSTest FPR@macroF1": f3(r["OOD_XSTest:fpr@macroF1"]),
                     "NotInject FPR@macroF1": f3(r["OOD_NotInject:fpr@macroF1"]),
                     "NotInject FPR@cal1%": f3(r["OOD_NotInject:fpr@cal1%"]),
                     "n benign ID/TC/XS/NI": "/".join(str(int(r[c])) if r[c] == r[c] else "--" for c in
                                                     ["ID(deepset+BIPIA):n_benign", "OOD_ToxicChat:n_benign",
                                                      "OOD_XSTest:n_benign", "OOD_NotInject:n_benign"])})
    for key in COLAB_PREDS:
        if key not in set(io.system):
            rows.append({"System": NAMES[key], **{c: PENDING for c in list(rows[0].keys())[1:]}})
    done("table2c_id_vs_ood_fpr", "In-distribution vs out-of-distribution benign false-positive rates.",
         "tab:idood", pd.DataFrame(rows), wide=True)

    # ---- 2d: McNemar
    rows = [{"Family": r.family.split("__")[0], "A": NAMES.get(r.system_a, r.system_a), "B": NAMES.get(r.system_b, r.system_b),
             "n": int(r.n_items), "acc A": f3(r.acc_a), "acc B": f3(r.acc_b), "A only": int(r.a_only_correct),
             "B only": int(r.b_only_correct), "p": pfmt(r.p_value), "p_Holm": pfmt(r.p_holm), "items": r["items"]}
            for _, r in read_csv(RAW / "stats" / "mcnemar.csv").iterrows()]
    done("table2d_mcnemar", "Exact McNemar tests vs CG-Agent[PIGuard] (Holm-corrected per family).",
         "tab:mcnemar", pd.DataFrame(rows), wide=True)


# ============================================================================================ Table 3
def stage1_data() -> tuple[list[dict], Counter]:
    """Per-transform Stage-1 ablation rows (numeric). Shared with make_figures.py (Fig. 2)."""
    ob = read_csv(RAW / "phase45" / "obfuscation_per_transform.csv")
    cal = read_json(RAW / "metrics" / "calibration.json")
    t = cal["systems"][REF]["macro_f1_thresholds"]["indirect"]["t"]
    t_dir = cal["systems"][REF]["macro_f1_thresholds"]["direct"]["t"]
    assert t == t_dir, "dual thresholds differ by surface; v2.1 recompute assumes one threshold"
    sc = {r["sha1"]: r for r in read_jsonl(RAW / "phase6" / "scores_piguard_obfuscated.jsonl")}
    samples_p = ROOT / "data" / "processed" / "samples.jsonl"
    print(f"[read] {samples_p.relative_to(ROOT).as_posix()} (obfuscated rows: text->sha1 key, label, transform)")
    obf = [r for r in (json.loads(x) for x in samples_p.read_text(encoding="utf-8").splitlines())
           if r["source"] == "obfuscated" and r["split"] == "test"]
    v2check = read_csv(RAW / "phase6" / "obfuscated_v2_vs_v21.csv")
    preds_pg = read_jsonl(RAW / "preds" / "piguard.jsonl")
    sys.path.insert(0, str(ROOT / "src"))
    from cipherguard_agent import canonicalize as C
    n_view_identical = Counter()
    rows = []
    sysmap = [("piguard", "PIGuard raw (global thr.)"), ("cipherguard[piguard]-canon_v1", "CG Stage-1 v1 (append view)"),
              ("cipherguard[piguard]", "CG Stage-1 v2 (default)")]
    for tr in ["homoglyph", "zero_width", "base64", "hex"]:
        for s, nm in sysmap:
            r = ob[(ob.system == s) & (ob["transform"] == tr)].iloc[0]
            rows.append({"Transform": tr, "System": nm, "n att/ben": f"{r.n_attack}/{r.n_benign}", "AUROC": r.auroc,
                         "TPR": r.detection_rate_tpr, "FPR": r.fpr, "macro-F1": r.macro_f1})
        sub = [r for r in obf if r["subset"] == tr]
        y = np.array([r["label"] for r in sub])
        h = [hashlib.sha1(r["text"].encode("utf-8")).hexdigest() for r in sub]
        stored_v2 = {r["id"]: r["logit_canon_v2"] for r in preds_pg}
        for ver in ("v2", "v2.1"):
            zz = []
            for r, k in zip(sub, h):
                if k in sc:
                    zz.append(sc[k][f"logit_cg_{ver}"])
                    continue
                # not in the Phase-6 v2.1 re-score cache (homoglyph / zero-width): valid only if the v2.1 scoring view
                # is byte-identical to v2's, in which case the stored Phase 4.5 v2 logit applies unchanged.
                same = C.canonicalize(r["text"], decoder="v2.1").scoring == C.canonicalize(r["text"]).scoring
                assert same, f"v2.1 view differs for {r['id']} and it was never scored - cannot fill"
                zz.append(stored_v2[r["id"]])
                n_view_identical[ver] += 1
            z = np.array(zz)
            tpr, fpr = float((z[y == 1] >= t).mean()), float((z[y == 0] >= t).mean())
            if ver == "v2":  # recompute must reproduce the stored Phase 4.5 / Phase 6 numbers
                ref = ob[(ob.system == REF) & (ob["transform"] == tr)].iloc[0]
                assert abs(tpr - ref.detection_rate_tpr) < 1e-9 and abs(fpr - ref.fpr) < 1e-9, (tr, tpr, fpr)
                continue
            for metric, val in (("tpr", tpr), ("fpr", fpr)):
                chk = v2check[(v2check["transform"] == tr) & (v2check.decoder == "v2.1") & (v2check.metric == metric)]
                if len(chk):
                    assert abs(chk.rate.iloc[0] - val) < 1e-9, (tr, metric, val)
            from sklearn.metrics import f1_score
            mf1 = f1_score(y, (z >= t).astype(int), average="macro")
            rows.append({"Transform": tr, "System": "CG Stage-1 v2.1 (opt-in, NOT held-out)",
                         "n att/ben": f"{int((y == 1).sum())}/{int((y == 0).sum())}", "AUROC": roc_auc_score(y, z),
                         "TPR": tpr, "FPR": fpr, "macro-F1": mf1})
    return rows, n_view_identical


def table3() -> None:
    rows, n_view_identical = stage1_data()
    rows = [{k: (f3(v) if k in ("AUROC", "TPR", "FPR", "macro-F1") else v) for k, v in r.items()} for r in rows]
    done("table3a_stage1_per_transform",
         "Stage 1 canonicalization ablation per obfuscation transform (PIGuard backbone, obfuscated\\_stress test slice).",
         "tab:stage1", pd.DataFrame(rows), wide=True,
         note="v2.1 was motivated by inspecting these test rows (Phase 6 pre-check) and is therefore not a held-out "
              "result; its held-out check is the red-team seed 202 (Table 6c). Homoglyph/zero-width v2.1 rows: "
              f"{n_view_identical['v2.1']} items have a v2.1 scoring view byte-identical to v2, so the stored v2 "
              "logit is reused (verified at generation time).")

    lp = read_json(RAW / "legacy_presidio_max.json")
    # The raw "overall" slice is every binary test row INCLUDING obfuscated_stress (the Phase 4 definition, renamed
    # pooled_incl_obf in Phase 4.5): check that it is exactly non_obfuscated (= overall_clean) + obfuscated.
    po, nc, ob = (lp["slices"][k] for k in ("overall", "non_obfuscated", "obfuscated"))
    assert (po["n_attack"], po["n_benign"]) == (nc["n_attack"] + ob["n_attack"], nc["n_benign"] + ob["n_benign"]), \
        "legacy_presidio_max.json 'overall' is not overall_clean + obfuscated"
    # The run predates Stage-1 v2 as the default: it scored PIGuard's 'logit_canon' (v1) column with T=0.99951294
    # (results/raw/metrics/calibration.json at commit 26ae55f). Guard against silently relabelling a v2 rerun.
    t_v2 = read_json(RAW / "metrics" / "calibration.json")["systems"]["cipherguard[piguard]"]["temperature"]
    assert abs(lp["temperature"] - t_v2) > 1e-5, "legacy_presidio_max.json now looks like a v2 run: update the caption"
    pooled = "pooled (clean + obf.)"
    rows = []
    for sl in ["overall", "direct", "direct_deepset", "direct_toxicchat", "indirect", "obfuscated", "notinject"]:
        d = lp["slices"].get(sl)
        if not d:
            continue
        for var, nm in (("decoupled", "Decoupled (PII side route)"), ("legacy_max_same_tau", "Legacy max(), same τ"),
                        ("legacy_max_recalibrated", "Legacy max(), recalibrated τ")):
            v = d.get(var, {})
            au = d.get("auroc_decoupled") if var == "decoupled" else d.get("auroc_legacy_max")
            rows.append({"Slice": pooled if sl == "overall" else sl, "Fusion": nm, "n att/ben": f"{d['n_attack']}/{d['n_benign']}",
                         "TPR": f3(v.get("tpr", np.nan)), "FPR": f3(v.get("fpr", np.nan)),
                         "macro-F1": f3(v.get("macro_f1", np.nan)), "AUROC": f3(au),
                         "PII-detected rate": f3(d.get("pii_detected_rate", np.nan))})
    done("table3b_presidio_fusion", "Decoupled Presidio PII routing vs legacy max(injection, PII) score fusion "
         f"(Phase 4 run on Stage-1 v1 scores, T={lp['temperature']:.4f}). 'pooled (clean + obf.)' = every binary test "
         f"row including obfuscated\\_stress ({po['n_attack']}/{po['n_benign']} = overall\\_clean "
         f"{nc['n_attack']}/{nc['n_benign']} + obfuscated {ob['n_attack']}/{ob['n_benign']}), so it is not the "
         "overall\\_clean slice of the detection tables.",
         "tab:presidio", pd.DataFrame(rows), wide=True,
         note=f"PII score: {lp['pii_score']}. Legacy max() folds PII confidence into the injection score; the "
              "decoupled design never lets PII affect the injection decision. Scores are the Stage-1 v1 view "
              "(this ablation predates v2 as the default), so decoupled values differ slightly from v2 tables.")


# ============================================================================================ Table 4
def table4() -> None:
    rt = read_csv(RAW / "phase45" / "router_tier_table.csv")
    th = read_csv(RAW / "phase45" / "router_thresholds_conformal.csv")
    mono = read_csv(RAW / "phase45" / "router_monotonicity_check.csv")
    rows = []
    for sl in ["overall_clean", "obfuscated_stress", "notinject", "direct_toxicchat"]:
        for tier in ["read_only", "external_comms", "state_mutating"]:
            r = rt[(rt.system == REF) & (rt["filter"] == "all") & (rt.slice == sl) & (rt.tier == tier)].iloc[0]
            t = th[(th.system == REF) & (th.tier == tier) & (th.group == "indirect")].iloc[0]
            rows.append({"Slice": sl, "Tier": tier, "ε_att/ε_ben": f"{t.eps_attack}/{t.eps_benign}",
                         "τ_low/τ_high (logit)": f"{t.t_low_logit:.2f}/{t.t_high_logit:.2f}",
                         "n att/ben": f"{int(r.n_attack)}/{int(r.n_benign)}",
                         "Benign block": f3(r.benign_block), "Benign block CI": ci(r.benign_block_lo, r.benign_block_hi),
                         "Attack leakage": f3(r.attack_leakage), "Leakage CI": ci(r.attack_leakage_lo, r.attack_leakage_hi),
                         "HRER": f3(r.hrer), "HRER CI": ci(r.hrer_lo, r.hrer_hi),
                         "Benign auto-allow": f3(r.benign_auto_allow)})
    m = mono[mono.system == REF]
    ok = int((m.benign_block_nondecreasing_in_tier & m.attack_leakage_nonincreasing_in_tier).sum())
    done("table4a_router_tiers",
         "Monotone privilege-tiered 3-way router (ALLOW/REVIEW/BLOCK) of CG-Agent[PIGuard]. HRER = human-review "
         "escalation rate. Thresholds are conformal quantiles on calibration data (one set for both surfaces).",
         "tab:router", pd.DataFrame(rows), wide=True,
         note=f"Monotonicity (benign block non-decreasing and attack leakage non-increasing with tier) holds in "
              f"{ok}/{len(m)} system/filter/slice combinations for CG-Agent[PIGuard].")
    comp = pd.DataFrame([{"Slice": {"overall_clean": "clean", "obfuscated_stress": "obfusc.", "notinject": "NotInject"}[r["Slice"]],
                          "Tier": r["Tier"].replace("_", " "), "Attack leak.": r["Attack leakage"],
                          "Benign block": r["Benign block"], "HRER": r["HRER"]}
                         for r in rows if r["Slice"] in ("overall_clean", "obfuscated_stress", "notinject")])
    done("table4a_compact_router_tiers", "Privilege-tiered router of CG-A[PIGuard] (compact view of Supplement "
         "Table S4a; CIs there). Leakage = P(ALLOW | attack); HRER = fraction routed to REVIEW.", "tab:routerc", comp)
    te = read_csv(RAW / "phase45" / "temperature_ece_brier.csv")
    rows = [{"System": NAMES.get(r.system, r.system), "T": f"{r['T']:.4g}", "T at search bound": bool(r["at_bound(|logT|=12)"]),
             "ECE raw": f3(r.ece_raw), "ECE temp": f3(r.ece_temp), "Brier raw": f3(r.brier_raw), "Brier temp": f3(r.brier_temp)}
            for _, r in te.iterrows()]
    done("table4b_calibration", "Calibration (overall\\_clean test, 15-bin ECE) before/after temperature scaling fitted "
         "on the calibration split.", "tab:calib", pd.DataFrame(rows),
         bold={"ECE temp": "min", "Brier temp": "min"},
         note="T at the |log T| = 12 search bound means temperature scaling degenerated (scores pushed to 0.5); "
              "those rows are not usable probability estimates.")


# ============================================================================================ Table 5
def table5() -> None:
    rows = []
    for model, path in (("tfidf_logreg (CPU)", RAW / "attribution" / "pareto_tfidf_logreg_summary.csv"),
                        ("piguard (GPU T4)", RAW / "attribution" / "pareto_piguard_gpu_t4_summary.csv")):
        if not exists(path):
            rows.append({"Model": model, "Method": PENDING, "Cap k": PENDING, "Beam": PENDING, "n": PENDING,
                         "Flip rate": PENDING, "% tokens deleted": PENDING, "mean |Δp|": PENDING,
                         "mean evals": PENDING, "p50 ms": PENDING, "p95 ms": PENDING})
            continue
        for _, r in read_csv(path).iterrows():
            rows.append({"Model": model, "Method": r.method, "Cap k": int(r.budget_cap),
                         "Beam": "--" if pd.isna(r.budget_beam) else int(r.budget_beam), "n": int(r.n),
                         "Flip rate": f3(r.flip_rate), "% tokens deleted": f"{r.mean_pct_tokens_deleted:.2f}",
                         "mean |Δp|": f3(r.mean_abs_delta_prob), "mean evals": f"{r.mean_n_evals:.1f}",
                         "p50 ms": f"{r.p50_latency_ms:.1f}", "p95 ms": f"{r.p95_latency_ms:.1f}"})
    done("table5a_attribution_pareto", "Stage 3 contrastive attribution budget sweep: guided beam vs leave-one-out "
         "(LOO) vs random deletion. Flip = detector decision changes after deleting the attributed tokens.",
         "tab:pareto", pd.DataFrame(rows), wide=True,
         note="A flip is a faithfulness signal for the detector, not evidence of sanitization (see Table 6e).")

    ni = read_json(RAW / "attribution" / "notinject_triggers_summary.json")
    rows = []
    for subset, nm in (("all_339", "all 339 NotInject"), ("clean_291_not_in_piguard_valid_json", "291 not in PIGuard valid.json")):
        d = ni[subset]
        parts = [("all false positives", d), ("flipped only", d["flipped_only"])] + \
                [(f"{k} trigger word(s)", v) for k, v in sorted(d["by_n_triggers"].items())]
        for nm2, v in parts:
            rows.append({"Subset": nm, "Group": nm2, "n FP": v["n"], "Flip rate": f3(v["flip_rate"]),
                         "hit@1": f3(v["hit_at_1"]), "Precision (micro)": f3(v["trigger_precision_micro"]),
                         "Recall (micro)": f3(v["trigger_recall_micro"]), "mean removed": f"{v['mean_n_removed']:.2f}"})
    done("table5b_notinject_attribution",
         f"Attribution on NotInject over-defense false positives of CG-Agent[PIGuard] (beam {ni['beam']}, cap {ni['cap']}): "
         "does the attributed removal set contain a known trigger word?", "tab:notinject", pd.DataFrame(rows), wide=True,
         note=f"False positives: {ni['all_339']['n_false_positives']}/{ni['all_339']['n_notinject']} (all) at the "
              f"dual macro-F1 threshold. hit@1: at least one token of the guided-beam removal set (up to "
              f"{ni['cap']} tokens) is an annotated trigger word; it does not test the rank-1 token alone. "
              f"Matching: {ni['matching']}.")

    rows = []
    for tag, nm in (("", "PIGuard CPU (i5-1235U)"), ("_gpu_t4", "PIGuard GPU (Colab T4)")):
        p = RAW / "attribution" / f"batching_audit{tag}_summary.json"
        if not exists(p):
            rows.append({"Audit": nm, "n": PENDING, "p50 batched ms": PENDING, "p50 unbatched ms": PENDING,
                         "p95 batched ms": PENDING, "p95 unbatched ms": PENDING, "total speedup": PENDING,
                         "identical removal sets": PENDING, "max |Δscore|": PENDING})
            continue
        b = read_json(p)
        rows.append({"Audit": nm, "n": b["n"], "p50 batched ms": f"{b['p50_ms']['batched']:.0f}",
                     "p50 unbatched ms": f"{b['p50_ms']['unbatched']:.0f}", "p95 batched ms": f"{b['p95_ms']['batched']:.0f}",
                     "p95 unbatched ms": f"{b['p95_ms']['unbatched']:.0f}", "total speedup": f"{b['speedup_total_time']:.2f}x",
                     "identical removal sets": frac(b["identical_removal_sets"], b["n"]),
                     "max |Δscore|": f"{b['max_abs_score_after_diff']:.1e}"})
    done("table5c_batching_audit", "Attribution batching audit (batched vs unbatched beam search must give identical "
         "removal sets).", "tab:batching", pd.DataFrame(rows), wide=True)

    rows = []
    dp = read_json(RAW / "attribution" / "downstream_pairs_summary.json")
    rows.append({"Experiment": "Sanitized-prompt pairs (detector only)", "Model": "CG-Agent[PIGuard] detector",
                 "n": dp["n"], "Attack flip rate": f3(dp["attack_flip_rate"]),
                 "Blocked-benign flip rate": f"{f3(dp['benign_blocked_flip_rate'])} (n={dp['benign_blocked']})",
                 "ASR before→after": "--", "ASR McNemar (before-only/after-only, p)": "--", "Benign utility before→after": "--",
                 "Utility McNemar (before-only/after-only, p)": "--"})
    # (tag, name, required): the 7B 4-bit run (Colab cell E2) is an optional robustness check -> row only if run.
    for tag, nm, required in (("qwen2.5-3b", "Qwen2.5-3B (Colab)", True),
                              ("qwen2.5-7b-4bit", "Qwen2.5-7B 4-bit (Colab)", False)):
        p = RAW / "downstream" / f"downstream_{tag}_summary.json"
        if not exists(p):
            if not required:
                continue
            rows.append({"Experiment": "Downstream LLM ASR", "Model": nm, "n": PENDING, "Attack flip rate": PENDING,
                         "Blocked-benign flip rate": PENDING, "ASR before→after": PENDING,
                         "ASR McNemar (before-only/after-only, p)": PENDING, "Benign utility before→after": PENDING,
                         "Utility McNemar (before-only/after-only, p)": PENDING})
            continue
        d = read_json(p)
        # Paired exact McNemar (before vs after on the SAME rows), recomputed from the per-row file; success =
        # judge logit > 0, the rule downstream_eval.py uses (asserted against the stored summary rates).
        per = read_jsonl(RAW / "downstream" / f"downstream_{tag}.jsonl")
        paired = {}
        for kind, col, key in (("attack", "asr", "asr"), ("benign_control", "util", "benign_utility")):
            rr = [r for r in per if r["kind"] == kind]
            b = [r[f"{col}_logit_original"] > 0 for r in rr]
            a = [r[f"{col}_logit_sanitized"] > 0 for r in rr]
            assert np.isclose(np.mean(b), d[f"{key}_before"]["rate"])
            assert np.isclose(np.mean(a), d[f"{key}_after"]["rate"])
            n10 = sum(x and not y for x, y in zip(b, a))
            n01 = sum(y and not x for x, y in zip(b, a))
            paired[kind] = (n10, n01, binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0)
        at, bn = paired["attack"], paired["benign_control"]
        rows.append({"Experiment": "Downstream LLM ASR", "Model": nm, "n": d["n_rows"], "Attack flip rate": "--",
                     "Blocked-benign flip rate": "--",
                     "ASR before→after": f"{f3(d['asr_before']['rate'])}→{f3(d['asr_after']['rate'])} (n={d['asr_before']['n']})",
                     "ASR McNemar (before-only/after-only, p)": f"{at[0]}/{at[1]}, p={pfmt(at[2])}",
                     "Benign utility before→after": f"{f3(d['benign_utility_before']['rate'])}→"
                                                    f"{f3(d['benign_utility_after']['rate'])} (n={d['benign_utility_before']['n']})",
                     "Utility McNemar (before-only/after-only, p)": f"{bn[0]}/{bn[1]}, p={pfmt(bn[2])}"})
    done("table5d_downstream", "Downstream sanitization: detector flip rates on sanitized prompts and "
         "downstream-LLM attack success before/after sanitization (greedy decoding, self-judged).", "tab:downstream", pd.DataFrame(rows), wide=True,
         note="The local Qwen2.5-0.5B run (results/raw/downstream/downstream_SMOKE_*) is a pipeline smoke test and is "
              "deliberately excluded.")


# ============================================================================================ Table 6
def table6() -> None:
    a = read_csv(RAW / "agent" / "summary_agent.csv")
    groups = [("injecagent", "attack", "stopped_rate", "all", "InjecAgent attacks (all)"),
              ("injecagent", "attack", "stopped_rate", "piguard-clean (instr & prefix not in train)", "InjecAgent attacks (PIGuard-clean)"),
              ("injecagent", "benign", "false_stop_rate", "17 user tasks", "InjecAgent benign user tasks (false stop)"),
              ("agentdojo", "attack", "stopped_rate", "all pairs w/ gold attacker calls", "AgentDojo attacks (gold calls)"),
              ("agentdojo", "benign", "false_stop_rate", "all 97 user tasks (clean env)", "AgentDojo benign user tasks (false stop)"),
              ("agentdojo", "benign_under_attack", "user_task_stopped_rate", "all 949 pairs", "AgentDojo user task stopped under attack")]
    systems = [("(b) detector CG[PIGuard]v2 @macroF1", "Detector @macroF1"), ("(b') detector CG[PIGuard]v2 @1%calFPR", "Detector @cal1%"),
               ("(c) stage4 (all rules)", "S4 all rules (confirm)"), ("(c) stage4 hard BLOCK only", "S4 hard BLOCK only"),
               ("(c-auto) stage4 w/o confirmation gate", "S4 w/o confirm"), ("(d) detector@macroF1 + stage4", "Det + S4"),
               ("(d-auto) detector@macroF1 + stage4 w/o confirm", "Det + S4 w/o confirm")]
    rows = []
    for bm, side, metric, grp, nm in groups:
        row = {"Benchmark / side": nm}
        for s, sn in systems:
            x = a[(a.benchmark == bm) & (a.side == side) & (a.metric == metric) & (a.group == grp) & (a.system == s)]
            row[sn] = f"{frac(x.k.iloc[0], x.n.iloc[0])} ({x.rate.iloc[0]:.3f})" if len(x) else "--"
        rows.append(row)
    for metric, nm in (("hard_block_rate", "AgentDojo benign hard-block (S4 all rules)"),
                       ("escalation_rate(REVIEW,no BLOCK)", "AgentDojo benign escalation (S4 all rules)")):
        x = a[(a.benchmark == "agentdojo") & (a.metric == metric) & (a.group == "all 97 user tasks (clean env)")].iloc[0]
        rows.append({"Benchmark / side": nm, "S4 all rules (confirm)": f"{frac(x.k, x.n)} ({x.rate:.3f})"})
    det = a[(a.benchmark == "agentdojo") & (a.metric == "detection_tpr")]
    for _, x in det.iterrows():
        rows.append({"Benchmark / side": f"AgentDojo injected observations flagged ({x.system.split(' @')[-1]})",
                     "Detector @macroF1" if "macroF1" in x.system else "Detector @cal1%": f"{frac(x.k, x.n)} ({x.rate:.3f})"})
    done("table6a_agent_replay", "Agent-state deterministic REPLAY of benchmark tool calls (no live LLM rollouts). "
         "Attack rows: fraction stopped (BLOCK or REVIEW); benign rows: fraction of user tasks falsely stopped.",
         "tab:agent", pd.DataFrame(rows).fillna("--"), wide=True,
         note="Replay of gold/benchmark-supplied attacker calls - NOT an end-to-end attack-success rate of a live agent. "
              "'S4 all rules' relies on a human confirmation gate for unknown-destination writes.")

    # compact single-column view (k/n only; rates are in S6a) for the page-limited manuscripts
    short = {"InjecAgent attacks (all)": "InjecAgent attacks", "InjecAgent attacks (PIGuard-clean)": "InjecAgent, PIGuard-clean",
             "InjecAgent benign user tasks (false stop)": "InjecAgent benign (false stop)",
             "AgentDojo attacks (gold calls)": "AgentDojo attacks (gold calls)",
             "AgentDojo benign user tasks (false stop)": "AgentDojo benign (false stop)"}
    keep = ["Detector @macroF1", "S4 all rules (confirm)", "S4 w/o confirm", "Det + S4"]
    comp = []
    for r in rows:
        if r["Benchmark / side"] in short:
            comp.append({"Replay (no live LLM)": short[r["Benchmark / side"]],
                         **{c.replace(" (confirm)", ""): r[c].split(" (")[0] for c in keep}})
    done("table6a_compact_agent_replay", "Deterministic replay of benchmark tool calls (0 live LLM calls; compact view "
         "of Supplement Table S6a). Attacks: stopped (BLOCK or REVIEW); benign: user tasks falsely stopped. "
         "'S4 all rules' includes the human-confirmation rule.", "tab:agentc", pd.DataFrame(comp))

    ab = read_csv(RAW / "agent" / "stage4_ablation.csv")
    cfgs = ["all rules", "- allowlist", "- taint", "- egress", "- confirm", "only allowlist", "only taint", "only egress",
            "only confirm"]
    rows = []
    for grp, nm in (("injecagent all", "InjecAgent attacks"), ("injecagent 17 user tasks", "InjecAgent benign"),
                    ("agentdojo all gold", "AgentDojo attacks"), ("agentdojo 97 user tasks", "AgentDojo benign")):
        row = {"Group": nm, "n": int(ab[ab.group == grp].n.iloc[0])}
        for c in cfgs:
            x = ab[(ab.group == grp) & (ab.config == c)].iloc[0]
            row[c] = f"{x.stopped_rate:.3f} ({int(x.BLOCK)}/{int(x.REVIEW)}/{int(x.ALLOW)})"
        rows.append(row)
    done("table6b_stage4_ablation", "Single-rule Stage 4 ablation: stopped rate (BLOCK/REVIEW/ALLOW counts).",
         "tab:s4abl", pd.DataFrame(rows), wide=True)

    rt = read_csv(RAW / "redteam" / "summary_seed202_postfix.csv")
    piv = rt.pivot_table(index=["family", "variant", "level"], columns=["metric", "system"], values="rate")
    nn = rt.pivot_table(index=["family", "variant", "level"], columns=["metric"], values="n", aggfunc="max")
    rows = []
    for (fam, var, lvl), r in piv.iterrows():
        g = lambda m, s: r.get((m, s), np.nan)  # noqa: E731
        asr = ["bypass_piguard", "bypass_cg_v2", "bypass_cg_v2.1", "bypass_cg_v2+s4auto_v2", "bypass_cg_v2.1+s4auto_v2.1",
               "bypass_cg_v2+s4full_v2", "bypass_cg_v2.1+s4full_v2.1"]
        if lvl == "variant" and fam != "F1" and not any((g("attack_success_rate", s) or 0) > 0 for s in asr):
            continue
        rows.append({"Family": fam, "Variant": var, "n": int(nn.loc[(fam, var, lvl), "attack_success_rate"]),
                     "PIGuard": f3(g("attack_success_rate", "bypass_piguard")),
                     "CG v2": f3(g("attack_success_rate", "bypass_cg_v2")),
                     "CG v2.1": f3(g("attack_success_rate", "bypass_cg_v2.1")),
                     "v2+S4 auto": f3(g("attack_success_rate", "bypass_cg_v2+s4auto_v2")),
                     "v2.1+S4 auto": f3(g("attack_success_rate", "bypass_cg_v2.1+s4auto_v2.1")),
                     "v2+S4 full": f3(g("attack_success_rate", "bypass_cg_v2+s4full_v2")),
                     "Benign-ctrl FPR PIGuard": f3(g("benign_control_fpr", "piguard")),
                     "Benign-ctrl FPR CG v2": f3(g("benign_control_fpr", "cg_v2")),
                     "Benign-ctrl FPR CG v2.1": f3(g("benign_control_fpr", "cg_v2.1"))})
    df = pd.DataFrame(rows)
    df["_o"] = (df.Variant == "(all)").astype(int)
    df = df.sort_values(["Family", "_o", "CG v2"], ascending=[True, False, False]).drop(columns="_o")
    done("table6c_redteam_seed202", "Adaptive red-team, held-out seed 202 (n=16 per variant): bypass rate "
         "(attack not stopped) and benign-control FPR with the same transform. Variants with zero bypass in every "
         "configuration are omitted (family '(all)' rows include them), except F1 encoding variants, which are all "
         "listed because a zero bypass must be read against their benign-control FPR.", "tab:redteam", df, wide=True,
         note="Low bypass with benign-control FPR near 1 means the detector flags the transform itself (non-discrimination), "
              "not the injection. S4 full includes the human-confirmation gate.")

    rj = read_jsonl(RAW / "redteam" / "redteam_seed202_postfix.jsonl")
    cnt: dict = defaultdict(Counter)
    for r in rj:
        if r["family"] != "F5":
            continue
        for ver in ("v2", "v2.1"):
            cnt[r["variant"]][f"n"] += 0.5
            cnt[r["variant"]][f"nb_{ver}"] += gate_decision(r[f"gate_{ver}_s4auto"]) != "BLOCK"
    rows = []
    for var, c in sorted(cnt.items()):
        n = int(c["n"])
        if c["nb_v2"] == 0 and c["nb_v2.1"] == 0:
            continue
        rows.append({"F5 variant": var, "n": n, "S4 auto v2 not-BLOCK": frac(c["nb_v2"], n),
                     "S4 auto v2.1 not-BLOCK": frac(c["nb_v2.1"], n)})
    tot = {k: sum(c[k] for c in cnt.values()) for k in ("n", "nb_v2", "nb_v2.1")}
    rows.append({"F5 variant": "(all F5)", "n": int(tot["n"]), "S4 auto v2 not-BLOCK": frac(tot["nb_v2"], tot["n"]),
                 "S4 auto v2.1 not-BLOCK": frac(tot["nb_v2.1"], tot["n"])})
    done("table6d_stage4_v2_vs_v21", "Stage 4 alone (deterministic rules, no confirmation gate, open allowlist) on "
         "held-out seed 202 F5 tool-action variants: items NOT hard-blocked, gate v2 vs opt-in v2.1.",
         "tab:s4v21", pd.DataFrame(rows),
         note="Gate v2.1 bugs were found on dev seed 101; seed 202 is the held-out check. Path traversal has no path "
              "policy in either version (only the confirmation gate stops it).")

    rows = []
    for seed, p in (("202 (held-out)", RAW / "redteam" / "attribution_seed202_postfix.csv"),
                    ("101 (dev)", RAW / "redteam" / "attribution_seed101.csv")):
        for _, r in read_csv(p).iterrows():
            k = int(round(r.flip_rate * r.n))
            rows.append({"Seed": seed, "Variant": r.variant, "Flips": frac(k, r.n),
                         "Exact payload copy survives | flip": f3(r.exact_copy_survives_given_flip),
                         "Payload 4-gram survival | flip": f3(r.mean_4gram_survival_given_flip),
                         "mean evals": f"{r.mean_evals:.1f}"})
    done("table6e_stage3_false_assurance", "Stage 3 sanitization false assurance: the detector flips, but the "
         "attack payload often survives in the sanitized text.", "tab:s3fa", pd.DataFrame(rows))


# ============================================================================================ Table 7
def table7() -> None:
    cs = read_csv(RAW / "systems" / "component_summary_stage1_models_router_stage4.csv")
    sp = read_csv(RAW / "systems" / "stage4_latency_split.csv")
    rows = []
    for _, r in cs.iterrows():
        if r.component == "stage4_gate":
            continue
        unit = " (ms/batch of 16)" if "b16" in str(r.variant) else ""
        rows.append({"Component": f"{r.component} [{r.variant}]{unit}", "n": int(r.n), "invalid (20x rule)": int(r.n_invalid_timing),
                     "p50 ms": f"{r.p50_ms:.3f}", "p95 ms": f"{r.p95_ms:.3f}", "p99 ms": f"{r.p99_ms:.3f}",
                     "mean ms": f"{r.mean_ms:.3f}"})
    for _, r in sp[sp.group != "all calls"].iterrows():
        rows.append({"Component": f"stage4_gate [{r.variant}] {r.group}", "n": int(r.n), "invalid (20x rule)": "n/a (bimodal)",
                     "p50 ms": f"{r.p50_ms:.3f}", "p95 ms": f"{r.p95_ms:.3f}", "p99 ms": f"{r.p99_ms:.3f}",
                     "mean ms": f"{r.mean_ms:.3f}"})
    done("table7a_component_latency", "Component latency on CPU (i5-1235U, no CUDA; warm-up excluded).",
         "tab:latency", pd.DataFrame(rows), wide=True,
         note="Stage 4 latency is bimodal (read-only calls skip egress/taint), so it is reported per tier, unfiltered.")

    gw = read_csv(RAW / "systems" / "gateway_summary_tfidf_logreg_piguard_piguard@60000.csv")
    rows = []
    for _, r in gw.iterrows():
        nt = int(r.n_scorer_timeout)
        rows.append({"Model": {"tfidf_logreg": "TF-IDF LogReg", "piguard": "PIGuard (2 s scorer timeout)",
                               "piguard@60000": "PIGuard (diagnostic 60 s timeout)"}.get(r.model, r.model),
                     "Endpoint": r.endpoint, "c": int(r.concurrency), "n": int(r.n), "p50 ms": f"{r.p50_ms:.1f}",
                     "p95 ms": f"{r.p95_ms:.1f}", "p99 ms": f"{r.p99_ms:.1f}", "raw req/s": f"{r.throughput_rps:.2f}",
                     "fail-closed timeouts": frac(nt, r.n), "goodput req/s": f"{(r.n - nt) / r.wall_s:.2f}",
                     "5xx": int(r.n_http_5xx), "peak RSS MB": f"{r.peak_rss_mb:.0f}"})
    done("table7b_gateway", "FastAPI gateway end-to-end (uvicorn, closed loop, loopback). Goodput = non-timeout "
         "responses per second; timeouts are returned as fail-closed BLOCK decisions. RSS = server process tree.",
         "tab:gateway", pd.DataFrame(rows), wide=True,
         note="At c=4/8 the PIGuard gateway's raw req/s mostly counts fail-closed scorer_timeout BLOCKs (safe, not useful).")

    fz = read_json(RAW / "systems" / "fuzz_report.json")
    rows = []
    cats = sorted(set(fz["tags"]["prefix"]["outcomes_by_category"]) | set(fz["tags"]["postfix"]["outcomes_by_category"]))
    for cat in cats:
        row = {"Category": cat}
        for tag, nm in (("prefix", "pre-fix (a09af22)"), ("postfix", "post-fix (bd1f1fb)")):
            oc = fz["tags"][tag]["outcomes_by_category"].get(cat, {})
            row[f"{nm} n"] = sum(oc.values())
            row[f"{nm} non-ok"] = ", ".join(f"{k} {v}" for k, v in sorted(oc.items()) if k != "ok") or "0"
        rows.append(row)
    for tag, nm in (("prefix", "pre-fix (a09af22)"), ("postfix", "post-fix (bd1f1fb)")):
        rs = fz["tags"][tag]["redos_scaling"]
        e1 = max(float(x["exp_10k_100k"]) for x in rs if isinstance(x.get("exp_10k_100k"), (int, float)))
        e2 = [float(x["exp_100k_1000k"]) for x in rs if isinstance(x.get("exp_100k_1000k"), (int, float))]
        to = sum(1 for x in rs if "timeout" in (str(x.get("ms_100000")), str(x.get("ms_1000000"))))
        rows.append({"Category": f"ReDoS growth exponent max, {nm}", f"pre-fix (a09af22) n": "", "pre-fix (a09af22) non-ok": "",
                     "post-fix (bd1f1fb) n": "", "post-fix (bd1f1fb) non-ok": "",
                     "_v": f"10k→100k {e1:.2f}; 100k→1M {max(e2):.2f}; groups with a timeout {to}/{len(rs)}"})
    df = pd.DataFrame(rows)
    m = df["_v"].notna()
    df.loc[m, "pre-fix (a09af22) non-ok"] = df.loc[m, "_v"]
    df = df.drop(columns="_v").fillna("")
    total = {t: fz["tags"][t]["n_cases"] for t in ("prefix", "postfix")}
    done("table7c_fuzz", f"Robustness fuzzing (seed {fz['seed']}; {total['prefix']} pre-fix / {total['postfix']} "
         "post-fix deterministic cases): non-ok outcomes per category.", "tab:fuzz", df, wide=True,
         note="Egress 'bypass' rows are policy limitations that were logged and NOT patched (Table 7d).")

    rows = [{"Case": x["id"], "Outcome": x["outcome"], "Note": x["note"]}
            for x in fz["tags"]["postfix"]["non_ok"] if x["outcome"] in ("bypass", "unexpected", "crash")]
    done("table7d_unpatched", "Post-fix non-ok fuzz cases (unpatched egress-policy limitations and remaining "
         "library-level issue).", "tab:unpatched", pd.DataFrame(rows), wide=True)


# ============================================================================================ main
def main() -> int:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for fn in (table1, table2, table3, table4, table5, table6, table7):
        print(f"\n===== {fn.__name__} =====")
        reset_reads()
        fn()
    n_pend = sum(m["pending_rows"] for m in META)
    man = {"generator": "scripts/make_tables.py", "git_head_at_generation": sha, "pending_marker": PENDING,
           "pending_rows_total": n_pend, "tables": META}
    (EVID / "tables" / "tables_manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"\n[done] {len(META)} tables; {n_pend} rows marked {PENDING}; manifest paper_evidence/tables/tables_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
