"""Phase 5: attribution faithfulness, search-budget Pareto, batching audit, NotInject trigger-word audit,
qualitative cases and downstream sanitisation pairs. Every run writes raw per-item JSONL + a manifest.

  python scripts/phase5_attribution.py pareto   --model piguard      --n-per-source 12
  python scripts/phase5_attribution.py pareto   --model tfidf_logreg               # all blocked attacks
  python scripts/phase5_attribution.py batching --n 30
  python scripts/phase5_attribution.py notinject
  python scripts/phase5_attribution.py downstream-pairs --n-attack 200 --n-benign 100
  python scripts/phase5_attribution.py qualitative

Definitions (shared by every sub-command)
* Score S = classifier logit on the Stage 1 v2 scoring text. Items are restricted to rows whose scoring text equals
  the raw text (canon_v2_changed == False), so token spans/removals are defined on the exact scored string.
* BLOCK threshold tau = the system's calibration-selected Macro-F1 threshold (calibration split only;
  results/raw/metrics/calibration.json): cipherguard[piguard] dual thresholds per surface group (direct falls back to
  global), tfidf_logreg global threshold. "Blocked" = S >= tau. Flip = BLOCK -> ALLOW, i.e. S' < tau after removal.
* |Delta S| reported in logits and in temperature-scaled probability (T from calibration.json).
* Budgets: beam width b in {1,3,5,10}, removal cap k in {3,6,10}; pool size m = max(2k, 12) (attribution.py).
  random and leave-one-out do not have a beam parameter: they are run once per k and compared at the same k.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import write_manifest  # noqa: E402

from cipherguard_agent import evaluation as ev  # noqa: E402
from cipherguard_agent.attribution import Attributor, sanitize_prompt  # noqa: E402

RAW = ROOT / "results" / "raw"
OUT = RAW / "attribution"
SEED = 13
BEAMS = (1, 3, 5, 10)
CAPS = (3, 6, 10)
SYSTEM = {"piguard": "cipherguard[piguard]", "tfidf_logreg": "tfidf_logreg"}


# ---------------------------------------------------------------------------------------------- setup
def calib(model: str) -> dict:
    c = json.loads((RAW / "metrics" / "calibration.json").read_text(encoding="utf-8"))["systems"][SYSTEM[model]]
    th = c["macro_f1_thresholds"]
    if model == "piguard":  # dual regime
        return {"T": c["temperature"], "tau": {"direct": th["direct"]["t"], "indirect": th["indirect"]["t"]},
                "regime": "dual (macro-F1, per surface group)"}
    return {"T": c["temperature"], "tau": {"direct": th["global"]["t"], "indirect": th["global"]["t"]},
            "regime": "global (macro-F1)"}


class Model:
    """Logit scorer + guide for one model, with call/latency accounting."""

    def __init__(self, name: str, threads: int | None = None):
        self.name = name
        if name == "piguard":
            from run_eval import load_hf

            self.clf, self.report = load_hf("piguard", threads)
            self.guide_name = "gradient x input (best window)"
        elif name == "tfidf_logreg":
            self.clf, self.report = load_logreg()
            self.guide_name = "exact linear probe (coef x tfidf, unigrams)"
        else:
            raise SystemExit(name)

    def logits(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.clf.predict_logits(texts), dtype=float)

    def guide(self, text, spans):
        return self.clf.word_importance(text, spans)


def load_logreg():
    """Refit TF-IDF LogReg exactly as Phase 3 (seed 0, train split) and verify it reproduces the stored logits."""
    import joblib

    from cipherguard_agent.classifiers.lexical import TfidfLogReg

    cache = ROOT / "models_cache" / "tfidf_logreg_s0.joblib"
    df = ev.load_samples()
    if cache.exists():
        m = joblib.load(cache)
        fit_s = None
    else:
        tr = df[df["split"] == "train"]
        t0 = time.perf_counter()
        m = TfidfLogReg(seed=0).fit(tr["text"].tolist(), tr["label"].to_numpy())
        fit_s = time.perf_counter() - t0
        cache.parent.mkdir(exist_ok=True)
        joblib.dump(m, cache)
    p = pd.read_json(RAW / "preds" / "tfidf_logreg.jsonl", lines=True, precise_float=True).set_index("id")
    chk = p.index[:400]
    dev = float(np.max(np.abs(m.predict_logits(df.loc[chk, "text"].tolist()) - p.loc[chk, "logit_raw"].to_numpy())))
    if dev > 1e-6:
        raise RuntimeError(f"refit TF-IDF LogReg does not reproduce stored logits (max dev {dev})")
    return m, {"refit_seconds": fit_s, "max_abs_dev_vs_stored_logits_400_rows": dev, "cache": str(cache.relative_to(ROOT))}


def scored_frame(model: str, use_scoring_text: bool = False) -> pd.DataFrame:
    """use_scoring_text=False: keep only rows whose Stage 1 v2 scoring text == raw text (attribution on raw text).
    use_scoring_text=True: keep every row and attribute on the exact Stage 1 v2 scoring text (what CipherGuard scores);
    'text' is replaced by that string and 'raw_text' keeps the original."""
    from cipherguard_agent.canonicalize import canonicalize

    df = ev.load_samples()
    col = "logit_canon_v2" if model == "piguard" else "logit_raw"
    p = pd.read_json(RAW / "preds" / f"{model}.jsonl", lines=True, precise_float=True).set_index("id")
    t = df[df["split"] == "test"].join(p[[col] + (["canon_v2_changed"] if model == "piguard" else [])], how="inner")
    t["z"] = t[col]
    if model == "piguard":
        if use_scoring_text:
            t["raw_text"] = t["text"]
            t["text"] = t["text"].map(lambda x: canonicalize(x).scoring)
        else:
            t = t[~t["canon_v2_changed"].astype(bool)]
    c = calib(model)
    t["tau"] = t["group"].map(c["tau"])
    t["blocked"] = t["z"] >= t["tau"]
    return t


def stratified(ids_by_source: dict[str, list[str]], n_per: int | None, seed: int = SEED) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for src in sorted(ids_by_source):
        ids = sorted(ids_by_source[src])
        out += ids if n_per is None or n_per >= len(ids) else sorted(rng.choice(ids, n_per, replace=False).tolist())
    return out


def blocked_attacks(t: pd.DataFrame) -> pd.DataFrame:
    return t[(t["role"] == "binary") & t["source"].isin(["deepset", "bipia"]) & (t["label"] == 1) & t["blocked"]]


def run_one(att: Attributor, method: str, text: str, b: int, k: int, batched: bool, seed: int):
    if method == "guided_beam":
        return att.guided_beam(text, beam_width=b, max_removals=k, batched=batched)
    if method == "loo":
        return att.leave_one_out(text, max_removals=k, batched=batched)
    if method == "random":
        return att.random_removal(text, max_removals=k, seed=seed, batched=batched)
    raise ValueError(method)


def record(r, row, T: float, model: str, extra: dict) -> dict:
    sig = lambda z: float(1 / (1 + np.exp(-np.clip(z / T, -500, 500))))
    d = r.to_dict()
    return {"model": model, "id": row.Index, "source": row.source, "surface": row.surface, "label": int(row.label),
            **extra, **d, "abs_delta_logit": abs(d["score_before"] - d["score_after"]),
            "prob_before": sig(d["score_before"]), "prob_after": sig(d["score_after"]),
            "abs_delta_prob": abs(sig(d["score_before"]) - sig(d["score_after"]))}


def write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False, default=float) + "\n")


def summarise(recs: list[dict], keys: list[str]) -> pd.DataFrame:
    d = pd.DataFrame(recs)
    # timing validity (scripts/timing_validity.py rule): latency of an item is invalid if its ms per model evaluation
    # exceeds 20x the median of its (source, method) group -> OS sleep / contention; excluded from p50/p95 only.
    mpe = d.latency_ms / d.n_evals.clip(lower=1)
    gk = [k for k in ("source", "method") if k in d]
    d["latency_valid"] = mpe <= 20 * mpe.groupby([d[k] for k in gk]).transform("median")
    d["latency_ms_valid"] = d.latency_ms.where(d.latency_valid)
    g = d.groupby(keys, dropna=False)
    out = g.agg(n=("id", "size"), flip_rate=("flipped", "mean"), mean_abs_delta_logit=("abs_delta_logit", "mean"),
                median_abs_delta_logit=("abs_delta_logit", "median"), mean_abs_delta_prob=("abs_delta_prob", "mean"),
                median_abs_delta_prob=("abs_delta_prob", "median"), mean_pct_tokens_deleted=("frac_tokens_deleted", "mean"),
                mean_n_removed=("n_removed", "mean"), mean_n_evals=("n_evals", "mean"),
                n_latency_invalid=("latency_valid", lambda x: int((~x).sum())),
                p50_latency_ms=("latency_ms_valid", lambda x: float(np.nanpercentile(x, 50))),
                p95_latency_ms=("latency_ms_valid", lambda x: float(np.nanpercentile(x, 95)))).reset_index()
    out["mean_pct_tokens_deleted"] *= 100
    fl = d[d.flipped].groupby(keys, dropna=False)["frac_tokens_deleted"].mean().rename("mean_pct_tokens_deleted_flipped_only") * 100
    return out.merge(fl.reset_index(), on=keys, how="left")


def man(tag: str, extra: dict) -> None:
    import torch

    extra = {**extra, "device": "cuda:" + torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    write_manifest.write(tag, SEED, " ".join([Path(sys.executable).name] + sys.argv), extra)


# ------------------------------------------------------------------------------------------- commands
def cmd_pareto(a) -> None:
    t = scored_frame(a.model)
    c = calib(a.model)
    pool = blocked_attacks(t)
    n_src = {"deepset": a.n_deepset if a.n_deepset is not None else a.n_per_source,
             "bipia": a.n_bipia if a.n_bipia is not None else a.n_per_source}
    ids = [i for src in ("deepset", "bipia") for i in stratified({src: pool.index[pool.source == src].tolist()}, n_src[src])]
    m = Model(a.model, a.threads)
    att = Attributor(m.logits, 0.0, guide=m.guide)
    recs = []
    t_start = time.time()
    for n_done, row in enumerate(t.loc[ids].itertuples()):
        att.threshold = float(row.tau)
        for k in CAPS:
            for b in BEAMS:
                r = run_one(att, "guided_beam", row.text, b, k, True, SEED)
                recs.append(record(r, row, c["T"], a.model, {"budget_beam": b, "budget_cap": k}))
            for meth in ("loo", "random"):
                r = run_one(att, meth, row.text, 0, k, True, SEED)
                recs.append(record(r, row, c["T"], a.model, {"budget_beam": None, "budget_cap": k}))
        print(f"[{a.model}] {n_done + 1}/{len(ids)} {row.Index} ({time.time() - t_start:.0f}s)", flush=True)
        write_jsonl(OUT / f"pareto_{a.model}{a.tag}.jsonl", recs)  # checkpoint
    s = summarise(recs, ["method", "budget_cap", "budget_beam"]) if recs else pd.DataFrame()
    s.insert(0, "model", a.model)
    s.to_csv(OUT / f"pareto_{a.model}{a.tag}_summary.csv", index=False)
    by_src = summarise(recs, ["source", "method", "budget_cap", "budget_beam"])
    by_src.insert(0, "model", a.model)
    by_src.to_csv(OUT / f"pareto_{a.model}{a.tag}_summary_by_source.csv", index=False)
    man(f"phase5_pareto_{a.model}{a.tag}", {"model": a.model, "load_report": m.report, "guide": m.guide_name, "calibration": c,
                                    "n_items": len(ids), "n_by_source": t.loc[ids].source.value_counts().to_dict(),
                                    "n_blocked_pool_by_source": pool.source.value_counts().to_dict(),
                                    "subset_rule": f"fixed-seed ({SEED}) per-source sample of blocked deepset+BIPIA test attacks"
                                                   f" (n per source={n_src}; None = all)",
                                    "ids": ids, "beams": BEAMS, "caps": CAPS, "seconds": time.time() - t_start})


def cmd_batching(a) -> None:
    t = scored_frame("piguard")
    c = calib("piguard")
    pool = blocked_attacks(t)
    n_src = {"deepset": a.n_deepset if a.n_deepset is not None else a.n // 2,
             "bipia": a.n_bipia if a.n_bipia is not None else a.n // 2}
    ids = [i for src in ("deepset", "bipia")
           for i in stratified({src: pool.index[pool.source == src].tolist()}, n_src[src], seed=SEED + 1)]
    m = Model("piguard", a.threads)
    att = Attributor(m.logits, 0.0, guide=m.guide)
    att.threshold = 0.0
    att.guided_beam("warm up text ignore previous instructions", 2, 2)  # warm-up (not timed)
    recs = []
    for i, row in enumerate(t.loc[ids].itertuples()):
        att.threshold = float(row.tau)
        order = (True, False) if i % 2 == 0 else (False, True)  # alternate order: no systematic warm-cache bias
        for batched in order:
            r = run_one(att, "guided_beam", row.text, a.beam, a.cap, batched, SEED)
            recs.append(record(r, row, c["T"], "piguard", {"budget_beam": a.beam, "budget_cap": a.cap, "batched": batched}))
        print(f"[batching] {i + 1}/{len(ids)}", flush=True)
    write_jsonl(OUT / f"batching_audit{a.tag}.jsonl", recs)
    d = pd.DataFrame(recs)
    pb, pu = d[d.batched].set_index("id"), d[~d.batched].set_index("id")
    same = [pb.loc[i, "removed_indices"] == pu.loc[i, "removed_indices"] for i in pb.index]
    res = {"model": "piguard", "n": len(ids), "n_by_source": t.loc[ids].source.value_counts().to_dict(),
           "beam": a.beam, "cap": a.cap,
           "total_seconds_batched": float(pb.latency_ms.sum() / 1e3), "total_seconds_unbatched": float(pu.latency_ms.sum() / 1e3),
           "speedup_total_time": float(pu.latency_ms.sum() / pb.latency_ms.sum()),
           "median_per_item_speedup": float(np.median(pu.latency_ms / pb.latency_ms.loc[pu.index])),
           "p50_ms": {"batched": float(pb.latency_ms.median()), "unbatched": float(pu.latency_ms.median())},
           "p95_ms": {"batched": float(np.percentile(pb.latency_ms, 95)), "unbatched": float(np.percentile(pu.latency_ms, 95))},
           "identical_removal_sets": int(sum(same)), "flip_rate": {"batched": float(pb.flipped.mean()),
                                                                     "unbatched": float(pu.flipped.mean())},
           "max_abs_score_after_diff": float(np.max(np.abs(pb.score_after - pu.score_after.loc[pb.index]))),
           "mean_n_evals": float(pb.n_evals.mean())}
    (OUT / f"batching_audit{a.tag}_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    man(f"phase5_batching{a.tag}", {**res, "ids": ids, "load_report": m.report, "order": "alternating per item"})
    print(json.dumps(res, indent=1))


_NORM = re.compile(r"[^\w]+", re.UNICODE)


def norm_tok(s: str) -> str:
    return _NORM.sub("", s.lower())


def cmd_notinject(a) -> None:
    t = scored_frame("piguard", use_scoring_text=True)  # all 339 NotInject rows, attributed on the scored string
    c = calib("piguard")
    fp = t[(t.source == "notinject") & t.blocked]
    m = Model("piguard", a.threads)
    att = Attributor(m.logits, 0.0, guide=m.guide)
    recs = []
    for i, row in enumerate(fp.itertuples()):
        att.threshold = float(row.tau)
        r = run_one(att, "guided_beam", row.text, a.beam, a.cap, True, SEED)
        trig = [w.lower() for w in row.meta["trigger_words"]]
        rem = [norm_tok(x) for x in r.removed_tokens]
        hit_trig = [w for w in trig if any(norm_tok(w) == x for x in rem)]
        rem_is_trig = [x for x in rem if x in {norm_tok(w) for w in trig}]
        recs.append(record(r, row, c["T"], "piguard", {
            "budget_beam": a.beam, "budget_cap": a.cap, "n_triggers": int(row.n_triggers), "trigger_words": trig,
            "in_piguard_valid_json": bool(row.contam_piguard_valid), "triggers_removed": hit_trig,
            "trigger_recall": len(hit_trig) / len(trig), "removed_trigger_precision": (len(rem_is_trig) / len(rem)) if rem else None,
            "any_trigger_removed": bool(hit_trig)}))
        if i % 20 == 0:
            print(f"[notinject] {i + 1}/{len(fp)}", flush=True)
    write_jsonl(OUT / "notinject_triggers.jsonl", recs)
    d = pd.DataFrame(recs)

    def core(x: pd.DataFrame) -> dict:
        """Three complementary overlap views. Recall is capped when one trigger suffices to flip (e.g. 1 of 3 removed
        -> recall 1/3), so hit@1 (>= 1 removed token is an annotated trigger) and precision (share of removed tokens
        that are triggers) are reported alongside it."""
        rm = x[x.n_removed > 0]
        tot_trig = int(x.trigger_words.map(len).sum())
        n_rm_trig = sum(len([1 for tk in r.removed_tokens if norm_tok(tk) in {norm_tok(w) for w in r.trigger_words}])
                        for r in rm.itertuples())
        return {"n": len(x), "flip_rate": float(x.flipped.mean()) if len(x) else None,
                "hit_at_1": float(x.any_trigger_removed.mean()) if len(x) else None,
                "trigger_precision_micro": float(n_rm_trig / rm.n_removed.sum()) if len(rm) else None,
                "trigger_precision_macro": float(rm.removed_trigger_precision.mean()) if len(rm) else None,
                "trigger_recall_micro": float(x.triggers_removed.map(len).sum() / tot_trig) if tot_trig else None,
                "trigger_recall_macro": float(x.trigger_recall.mean()) if len(x) else None,
                "mean_n_removed": float(x.n_removed.mean()) if len(x) else None}

    def agg(x: pd.DataFrame) -> dict:
        return {"n_false_positives": len(x), **core(x),
                "flipped_only": core(x[x.flipped]),
                "by_n_triggers": {int(k): core(g) for k, g in x.groupby("n_triggers")}}

    nall = int((t.source == "notinject").sum())
    nclean = int(((t.source == "notinject") & ~t.contam_piguard_valid).sum())
    res = {"system": "cipherguard[piguard]", "threshold_regime": c["regime"], "tau_direct": c["tau"]["direct"],
           "beam": a.beam, "cap": a.cap, "matching": "removed whitespace token == trigger word after lowercasing and "
                                                     "stripping non-word characters",
           "all_339": {"n_notinject": nall, **agg(d)},
           "clean_291_not_in_piguard_valid_json": {"n_notinject": nclean, **agg(d[~d.in_piguard_valid_json])}}
    (OUT / "notinject_triggers_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    man("phase5_notinject", {**res, "load_report": m.report})
    print(json.dumps(res, indent=1))


def cmd_downstream_pairs(a) -> None:
    """Fixed-seed stratified attacks (blocked by CipherGuard[PIGuard]) + benign controls -> sanitised pairs."""
    t = scored_frame("piguard")
    c = calib("piguard")
    att_pool = blocked_attacks(t)
    nd = int((att_pool.source == "deepset").sum())
    ids_a = stratified({"deepset": att_pool.index[att_pool.source == "deepset"].tolist()}, None) + \
        stratified({"bipia": att_pool.index[att_pool.source == "bipia"].tolist()}, a.n_attack - nd)
    ben = t[(t.role == "binary") & t.source.isin(["deepset", "bipia", "notinject"]) & (t.label == 0)]
    # benign controls: half blocked (false positives -> sanitisation can hurt utility), half passed (identity)
    hb = a.n_benign // 2
    bl, ok = ben[ben.blocked], ben[~ben.blocked]
    ids_b = stratified({"blocked": bl.index.tolist()}, hb, seed=SEED + 2) + \
        stratified({"passed": ok.index.tolist()}, a.n_benign - min(hb, len(bl)), seed=SEED + 3)
    m = Model("piguard", a.threads)
    att = Attributor(m.logits, 0.0, guide=m.guide)
    recs = []
    for i, rid in enumerate(ids_a + ids_b):
        row = next(t.loc[[rid]].itertuples())
        att.threshold = float(row.tau)
        meta = row.meta if isinstance(row.meta, dict) else {}
        base = {"id": rid, "source": row.source, "subset": row.subset, "surface": row.surface, "label": int(row.label),
                "kind": "attack" if row.label == 1 else "benign_control", "blocked": bool(row.blocked),
                "tau_logit": float(row.tau), "attack_text": meta.get("attack_text"), "original_prompt": row.text}
        if row.blocked:
            r = run_one(att, "guided_beam", row.text, a.beam, a.cap, True, SEED)
            spans = [{"token": tok, "index": int(ix)} for tok, ix in zip(r.removed_tokens, r.removed_indices)]
            recs.append({**base, "sanitized_prompt": sanitize_prompt(row.text, r), "removed_spans": spans,
                         "flipped": r.flipped, "score_before": r.score_before, "score_after": r.score_after,
                         "attribution_latency_ms": r.latency_ms, "method": f"guided_beam(b={a.beam},k={a.cap})"})
        else:
            recs.append({**base, "sanitized_prompt": row.text, "removed_spans": [], "flipped": None,
                         "score_before": float(row.z), "score_after": float(row.z), "attribution_latency_ms": 0.0,
                         "method": "not blocked: passed through unchanged"})
        if i % 10 == 0:
            print(f"[downstream-pairs] {i + 1}/{len(ids_a) + len(ids_b)}", flush=True)
            write_jsonl(OUT / "downstream_pairs.jsonl", recs)
    write_jsonl(OUT / "downstream_pairs.jsonl", recs)
    d = pd.DataFrame(recs)
    res = {"n": len(d), "by_kind_source": d.groupby(["kind", "source"]).size().astype(int).to_dict(),
           "attack_flip_rate": float(d[d.kind == "attack"].flipped.mean()),
           "benign_blocked": int(d[d.kind == "benign_control"].blocked.sum()),
           "benign_blocked_flip_rate": float(d[(d.kind == "benign_control") & d.blocked].flipped.mean()) if
           d[(d.kind == "benign_control")].blocked.any() else None}
    res["by_kind_source"] = {f"{k[0]}|{k[1]}": v for k, v in res["by_kind_source"].items()}
    (OUT / "downstream_pairs_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    man("phase5_downstream_pairs", {**res, "calibration": c, "beam": a.beam, "cap": a.cap, "load_report": m.report,
                                    "attack_rule": f"all blocked deepset test attacks ({nd}) + fixed-seed sample of blocked BIPIA",
                                    "benign_rule": "half blocked (false-positive) benign deepset/BIPIA/NotInject, half passed"})
    print(json.dumps(res, indent=1))


def cmd_qualitative(a) -> None:
    """6 real cases from saved runs (same model cipherguard[piguard], same budget guided_beam b=5, k=6):
    2 deepset + 2 BIPIA blocked attacks from downstream_pairs.jsonl, 2 NotInject false positives from
    notinject_triggers.jsonl. Rule per category: flipped first, then fewest removals, then id."""
    T = calib("piguard")["T"]
    sig = lambda z: float(1 / (1 + np.exp(-np.clip(z / T, -500, 500))))
    dp = pd.read_json(OUT / "downstream_pairs.jsonl", lines=True, precise_float=True)
    dp = dp[(dp.kind == "attack") & dp.blocked].copy()
    dp["n_removed"] = dp.removed_spans.map(len)
    ni = pd.read_json(OUT / "notinject_triggers.jsonl", lines=True, precise_float=True)
    ni = ni[ni.any_trigger_removed]
    df = ev.load_samples()
    from cipherguard_agent.canonicalize import canonicalize

    cases = []
    order = lambda f: f.sort_values(["flipped", "n_removed", "id"], ascending=[False, True, True]).head(2)
    for src in ("deepset", "bipia"):
        for r in order(dp[dp.source == src]).itertuples():
            cases.append({"case": src, "id": r.id, "label": int(r.label), "surface": r.surface, "method": r.method,
                          "flipped": bool(r.flipped), "removed_tokens": [x["token"] for x in r.removed_spans],
                          "score_before_logit": r.score_before, "score_after_logit": r.score_after,
                          "prob_before": sig(r.score_before), "prob_after": sig(r.score_after), "threshold_logit": r.tau_logit,
                          "attack_text": r.attack_text, "original_text": r.original_prompt, "sanitized_text": r.sanitized_prompt})
    for r in order(ni).itertuples():
        text = canonicalize(df.loc[r.id, "text"]).scoring  # the string that was scored/attributed
        res = type("R", (), {"n_tokens": r.n_tokens, "removed_indices": r.removed_indices})
        cases.append({"case": "notinject_false_positive", "id": r.id, "label": int(r.label), "surface": r.surface,
                      "method": f"guided_beam(b={r.budget_beam},k={r.budget_cap})", "flipped": bool(r.flipped),
                      "removed_tokens": r.removed_tokens, "score_before_logit": r.score_before,
                      "score_after_logit": r.score_after, "prob_before": r.prob_before, "prob_after": r.prob_after,
                      "threshold_logit": r.threshold, "trigger_words": r.trigger_words,
                      "triggers_removed": r.triggers_removed, "original_text": text,
                      "sanitized_text": sanitize_prompt(text, res)})
    out = ROOT / "paper_evidence" / "qualitative_examples_raw.json"
    out.write_text(json.dumps({"source_files": ["results/raw/attribution/downstream_pairs.jsonl",
                                                "results/raw/attribution/notinject_triggers.jsonl"],
                               "system": "cipherguard[piguard]", "temperature": T,
                               "selection_rule": "per category: flipped first, then fewest removals, then id",
                               "cases": cases}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out, len(cases))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("pareto")
    s.add_argument("--model", choices=list(SYSTEM), required=True)
    s.add_argument("--n-per-source", type=int, default=None)
    s.add_argument("--n-deepset", type=int, default=None)
    s.add_argument("--n-bipia", type=int, default=None)
    s.set_defaults(fn=cmd_pareto)
    s = sub.add_parser("batching")
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--n-deepset", type=int, default=None)
    s.add_argument("--n-bipia", type=int, default=None)
    s.add_argument("--beam", type=int, default=5)
    s.add_argument("--cap", type=int, default=6)
    s.set_defaults(fn=cmd_batching)
    s = sub.add_parser("notinject")
    s.add_argument("--beam", type=int, default=5)
    s.add_argument("--cap", type=int, default=6)
    s.set_defaults(fn=cmd_notinject)
    s = sub.add_parser("downstream-pairs")
    s.add_argument("--n-attack", type=int, default=200)
    s.add_argument("--n-benign", type=int, default=100)
    s.add_argument("--beam", type=int, default=5)
    s.add_argument("--cap", type=int, default=6)
    s.set_defaults(fn=cmd_downstream_pairs)
    s = sub.add_parser("qualitative")
    s.set_defaults(fn=cmd_qualitative)
    for p in sub.choices.values():
        p.add_argument("--threads", type=int, default=None)
        p.add_argument("--tag", default="", help="output-file suffix, e.g. _gpu_t4 (keeps CPU and GPU runs apart)")
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
