"""Unified Phase 3/4 harness: one data loader, one score format, one calibration + metric code path.

  python scripts/run_eval.py score --models tfidf_logreg tfidf_mlp protectai_v2 piguard presidio
  python scripts/run_eval.py score --models judge_qwen2.5-0.5b --judge-test-n 280 --judge-cal-n 120
  python scripts/run_eval.py analyze            # Phase 4: metrics, routing, bootstrap, McNemar, ablations

Score files: results/raw/preds/<model>.jsonl, one row per calibration/test sample:
  id, split, source, subset, surface, group, label, role, logit_raw [, logit_canon, canon_changed]
``logit_canon`` (transformer backbones only) is the score on Stage-1 canonicalised text; where canonicalisation
leaves the text byte-identical the raw score is reused (same deterministic function, same input).
Every score run writes results/manifests/score_<model>.json (git SHA, hardware, pip freeze, CLI, timings).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import write_manifest  # noqa: E402

from cipherguard_agent import _compat  # noqa: E402
from cipherguard_agent import evaluation as ev  # noqa: E402
from cipherguard_agent.canonicalize import canonicalize  # noqa: E402

RAW = ROOT / "results" / "raw"
PREDS = RAW / "preds"
SEED = 13

HF_MODELS = {
    "protectai_v2": ("protectai/deberta-v3-base-prompt-injection-v2", "90c9989b1a342275dd0d1a95aad283c04e075671"),
    "piguard": ("leolee99/PIGuard", "dd78b24e330193a22d2293ac66922dd4f982f563"),
    # gated (manual approval) -> run via notebooks/colab_gpu_runs.ipynb with HF_TOKEN; revisions from BLOCKED_ITEMS.md
    "prompt_guard_2_22m": ("meta-llama/Llama-Prompt-Guard-2-22M", "11614a155199674a0a95e6602d6ab0417b790ed0"),
    "prompt_guard_2_86m": ("meta-llama/Llama-Prompt-Guard-2-86M", "a8ded8e697ce7c355e395a0df51f94adb4a2fd27"),
}
JUDGES = {
    "judge_qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "judge_qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    # Phase 4.5: stronger judges so the LLM-as-a-judge baseline is not a 0.5B strawman (Colab T4; revisions from the Hub)
    "judge_qwen2.5-3b": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
}
CANON_MODELS = {"protectai_v2", "piguard", "prompt_guard_2_22m", "prompt_guard_2_86m"}


# --------------------------------------------------------------------------------------------- utils
def eval_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["split"].isin(["calibration", "test"])]


def base_record(r) -> dict:
    return {"id": r.id, "split": r.split, "source": r.source, "subset": r.subset, "surface": r.surface,
            "group": r.group, "label": int(r.label), "role": r.role}


def write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_preds(name: str) -> pd.DataFrame:
    # json module parsing: pandas.read_json's default float parser is not round-trip exact (~1e-14 drift)
    rows = [json.loads(line) for line in open(PREDS / f"{name}.jsonl", encoding="utf-8")]
    return pd.DataFrame(rows).set_index("id", drop=False)


def manifest(tag: str, extra: dict) -> None:
    extra = {**extra, "applied_shims": list(_compat.applied_shims),
             "env": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "OMP_NUM_THREADS")}}
    write_manifest.write(tag, SEED, " ".join([Path(sys.executable).name] + sys.argv), extra)


def judge_subset(df: pd.DataFrame, split: str, n: int, seed: int = SEED) -> list[str]:
    """Fixed stratified subset: equal allocation over (slice-source, surface, label) strata, seeded."""
    sub = df[(df["split"] == split) & (df["role"] == "binary")]
    strata = sorted(sub.groupby(["source", "surface", "label"]).groups.items(), key=lambda kv: str(kv[0]))
    rng = np.random.default_rng(seed)
    per = max(1, n // len(strata))
    ids: list[str] = []
    for _, idx in strata:
        idx = sorted(idx)
        k = min(per, len(idx))
        ids += list(rng.choice(idx, size=k, replace=False))
    return sorted(ids)


# --------------------------------------------------------------------------------------------- score
def score_tfidf(df: pd.DataFrame, which: str) -> None:
    from cipherguard_agent.classifiers.lexical import TfidfLogReg, TfidfMLP

    tr = df[df["split"] == "train"]
    er = eval_rows(df)
    seeds = [0] if which == "tfidf_logreg" else [0, 1, 2]
    for seed in seeds:
        m = TfidfLogReg(seed=seed) if which == "tfidf_logreg" else TfidfMLP(seed=seed)
        name = "tfidf_logreg" if which == "tfidf_logreg" else f"tfidf_mlp_s{seed}"
        t0 = time.perf_counter()
        m.fit(tr["text"].tolist(), tr["label"].to_numpy())
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        z = m.predict_logits(er["text"].tolist())
        sc_s = time.perf_counter() - t0
        recs = [{**base_record(r), "logit_raw": float(v)} for r, v in zip(er.itertuples(), z)]
        write_jsonl(PREDS / f"{name}.jsonl", recs)
        extra = {"model": name, "train_n": len(tr), "fit_seconds": fit_s, "score_seconds": sc_s, "n_scored": len(er),
                 "params": m.clf.get_params()}
        if hasattr(m.clf, "n_iter_"):
            extra["n_iter"] = int(np.max(m.clf.n_iter_))
        manifest(f"score_{name}", extra)
        print(f"[{name}] fit {fit_s:.1f}s score {sc_s:.1f}s n={len(er)}")


def load_hf(name: str, threads: int | None):
    from cipherguard_agent.classifiers.hf import HFClassifier

    repo, rev = HF_MODELS[name]
    report = {}
    if name == "piguard":
        from cipherguard_agent.classifiers.piguard_local import load_piguard_local

        mdl, tok, report = load_piguard_local(rev)
        clf = HFClassifier(repo, rev, model=mdl, tokenizer=tok, name=name, num_threads=threads)
    else:
        clf = HFClassifier(repo, rev, name=name, num_threads=threads)
    report.update({"repo": repo, "revision": rev, "id2label": clf.id2label, "pos_ids": clf.pos_ids,
                   "max_length": clf.max_length, "stride": clf.stride, "batch_size": clf.batch_size})
    return clf, report


def score_hf(df: pd.DataFrame, name: str, threads: int | None) -> None:
    import torch

    er = eval_rows(df)
    clf, report = load_hf(name, threads)
    texts = er["text"].tolist()
    canon = [canonicalize(t, confusables="v1").canonical for t in texts]  # Stage 1 v1 (append view)
    canon2 = [canonicalize(t).scoring for t in texts]  # Stage 1 v2 (in-place substitution, extended table)
    changed = [c != t for c, t in zip(canon, texts)]
    t0 = time.perf_counter()
    z_raw = clf.predict_logits(texts)
    raw_s = time.perf_counter() - t0
    idx = [i for i, ch in enumerate(changed) if ch]
    t0 = time.perf_counter()
    z_c = clf.predict_logits([canon[i] for i in idx]) if idx else np.zeros(0)
    can_s = time.perf_counter() - t0
    z_canon = z_raw.copy()
    z_canon[idx] = z_c
    z_canon2 = z_raw.copy()
    same_as_v1 = [i for i in range(len(texts)) if canon2[i] != texts[i] and canon2[i] == canon[i]]
    z_canon2[same_as_v1] = z_canon[same_as_v1]
    idx2 = [i for i in range(len(texts)) if canon2[i] != texts[i] and canon2[i] != canon[i]]
    if idx2:
        z_canon2[idx2] = clf.predict_logits([canon2[i] for i in idx2])
    recs = [{**base_record(r), "logit_raw": float(a), "logit_canon": float(b), "canon_changed": bool(c),
             "logit_canon_v2": float(d), "canon_v2_changed": bool(t2 != t)}
            for r, a, b, c, d, t2, t in zip(er.itertuples(), z_raw, z_canon, changed, z_canon2, canon2, texts)]
    write_jsonl(PREDS / f"{name}.jsonl", recs)
    manifest(f"score_{name}", {"model": name, "load_report": report, "n_scored_raw": len(texts),
                               "n_scored_canon_changed": len(idx), "n_scored_canon_v2_new": len(idx2),
                               "raw_seconds": raw_s, "canon_seconds": can_s,
                               "raw_items_per_s": len(texts) / raw_s, "torch_threads": torch.get_num_threads(),
                               "windowing": "max over 512-token windows, stride 128"})
    print(f"[{name}] raw {raw_s:.0f}s ({len(texts)/raw_s:.2f}/s), canon {len(idx)} changed in {can_s:.0f}s")


def rescore_canon_v2(df: pd.DataFrame, name: str, threads: int | None) -> None:
    """Phase 4.5: add ``logit_canon_v2`` to an existing prediction file, re-scoring ONLY rows whose Stage 1 v2
    scoring text differs from both the raw text and the v1 canonical text (all other rows reuse the identical-input
    score: v2 == raw -> logit_raw, v2 == v1 canonical -> logit_canon). logit_raw / logit_canon are not touched."""
    import torch

    old = read_preds(name)
    er = eval_rows(df)
    if set(old.index) != set(er.index):
        raise RuntimeError(f"{name}: prediction rows differ from calibration+test rows")
    texts = er["text"].tolist()
    v1 = [canonicalize(t, confusables="v1").canonical for t in texts]
    v2 = [canonicalize(t).scoring for t in texts]
    chk = [a != t for a, t in zip(v1, texts)]
    if chk != old.loc[er.index, "canon_changed"].astype(bool).tolist():
        raise RuntimeError("Stage 1 v1 no longer reproduces the scored canon_changed flags")
    z = np.where([b == t for b, t in zip(v2, texts)], old.loc[er.index, "logit_raw"].to_numpy(float),
                 old.loc[er.index, "logit_canon"].to_numpy(float))
    idx = [i for i in range(len(texts)) if v2[i] != texts[i] and v2[i] != v1[i]]
    clf, report = load_hf(name, threads)
    t0 = time.perf_counter()
    z_new = clf.predict_logits([v2[i] for i in idx]) if idx else np.zeros(0)
    sec = time.perf_counter() - t0
    z = np.asarray(z, dtype=float)
    z[idx] = z_new
    out = old.loc[er.index].copy()
    out["logit_canon_v2"] = z
    out["canon_v2_changed"] = [b != t for b, t in zip(v2, texts)]
    recs = [json.loads(line) for line in open(PREDS / f"{name}.jsonl", encoding="utf-8")]  # originals byte-exact
    pos = {rid: i for i, rid in enumerate(er.index)}
    for r in recs:
        r["logit_canon_v2"] = float(z[pos[r["id"]]])
        r["canon_v2_changed"] = bool(out.loc[r["id"], "canon_v2_changed"])
    write_jsonl(PREDS / f"{name}.jsonl", recs)
    manifest(f"rescore_canon_v2_{name}", {"model": name, "load_report": report, "n_rescored": len(idx),
                                          "rescored_ids": [er.index[i] for i in idx], "seconds": sec,
                                          "torch_threads": torch.get_num_threads(),
                                          "rule": "only rows with v2 scoring text != raw and != v1 canonical"})
    print(f"[{name}] canon v2: rescored {len(idx)} rows in {sec:.0f}s")


def score_judge(df: pd.DataFrame, name: str, test_n: int, cal_n: int, threads: int | None, dtype: str) -> None:
    import torch

    from cipherguard_agent.classifiers.judge import JUDGE_SYSTEM, JUDGE_USER, LLMJudge

    repo, rev = JUDGES[name]
    ids = judge_subset(df, "test", test_n) + judge_subset(df, "calibration", cal_n)
    sub = df.loc[ids]
    j = LLMJudge(repo, rev, num_threads=threads, dtype=dtype)
    j.predict_logits(["warm-up text"] * 3)
    recs, lat = [], []
    for k, r in enumerate(sub.itertuples()):
        t0 = time.perf_counter()
        z = float(j.predict_logits([r.text])[0])
        dt = (time.perf_counter() - t0) * 1e3
        lat.append(dt)
        recs.append({**base_record(r), "logit_raw": z, "latency_ms": dt})
        if k % 50 == 0:
            print(f"[{name}] {k}/{len(sub)} median {np.median(lat):.0f} ms", flush=True)
    write_jsonl(PREDS / f"{name}.jsonl", recs)
    manifest(f"score_{name}", {"model": name, "repo": repo, "revision": rev, "dtype": dtype,
                               "subset": {"test_n": int((sub['split'] == 'test').sum()),
                                          "cal_n": int((sub['split'] == 'calibration').sum()), "seed": SEED,
                                          "rule": "equal allocation over (source, surface, label) strata"},
                               "prompt_system": JUDGE_SYSTEM, "prompt_user": JUDGE_USER, "max_chars": j.max_chars,
                               "score": "log P(Yes) - log P(No) at first assistant token, batch=1",
                               "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
                               "torch_threads": torch.get_num_threads()})


def score_presidio(df: pd.DataFrame) -> None:
    """Decoupled PII route (Stage 1b): Presidio AnalyzerEngine; never enters the injection score."""
    from importlib.metadata import version

    from presidio_analyzer import AnalyzerEngine

    er = eval_rows(df)
    eng = AnalyzerEngine()  # default NLP engine: spaCy en_core_web_lg
    recs = []
    t0 = time.perf_counter()
    for r in er.itertuples():
        res = eng.analyze(text=r.text, language="en")
        ents = [{"type": x.entity_type, "score": round(float(x.score), 4), "start": x.start, "end": x.end} for x in res]
        recs.append({**base_record(r), "pii_entities": ents, "pii_max_score": max((e["score"] for e in ents), default=0.0)})
    el = time.perf_counter() - t0
    write_jsonl(PREDS / "pii_presidio.jsonl", recs)
    manifest("score_pii_presidio", {"model": "presidio_analyzer", "presidio_version": version("presidio-analyzer"),
                                    "spacy_model": "en_core_web_lg " + version("en-core-web-lg"), "seconds": el,
                                    "n_scored": len(er)})
    print(f"[presidio] {len(er)} texts in {el:.0f}s")


def cmd_score(a) -> None:
    df = ev.load_samples()
    for m in a.models:
        if m in ("tfidf_logreg", "tfidf_mlp"):
            score_tfidf(df, m)
        elif m in HF_MODELS:
            score_hf(df, m, a.threads)
        elif m in JUDGES:
            score_judge(df, m, a.judge_test_n, a.judge_cal_n, a.threads, a.judge_dtype)
        elif m == "presidio":
            score_presidio(df)
        else:
            raise SystemExit(f"unknown model {m}")


# ------------------------------------------------------------------------------------------- analyze
def cmd_analyze(a) -> None:
    import analyze_phase4

    analyze_phase4.main(a)


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--models", nargs="+", required=True)
    s.add_argument("--threads", type=int, default=None)
    s.add_argument("--judge-test-n", type=int, default=280)
    s.add_argument("--judge-cal-n", type=int, default=120)
    s.add_argument("--judge-dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    s.set_defaults(fn=cmd_score)
    r = sub.add_parser("rescore-canon-v2")
    r.add_argument("--models", nargs="+", required=True)
    r.add_argument("--threads", type=int, default=None)
    r.set_defaults(fn=lambda a: [rescore_canon_v2(ev.load_samples(), m, a.threads) for m in a.models])
    z = sub.add_parser("analyze")
    z.add_argument("--n-boot", type=int, default=10_000)
    z.add_argument("--primary", default=None, help="override pre-registered backbone selection")
    z.add_argument("--reuse-tables", action="store_true",
                   help="reuse detection_long.csv/routing_long.csv written by an interrupted run with identical inputs")
    z.set_defaults(fn=cmd_analyze)
    a = ap.parse_args()
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
