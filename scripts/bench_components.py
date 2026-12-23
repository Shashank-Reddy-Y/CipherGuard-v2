"""Phase 7 component-level latency microbenchmarks (CPU, warm-up excluded). Every timed call is saved as a raw row.

  python scripts/bench_components.py            # all components
  python scripts/bench_components.py --only stage4

Fixed stratified batch (seed 13, test split): 70 deepset (short direct prompts), 65 BIPIA (long documents),
65 obfuscated (encoded/homoglyph/zero-width) = 200 items. Token lengths = PIGuard tokenizer, no truncation.

Components (rows in results/raw/systems/component_latency.jsonl, one per timed call):
* stage1_canon v2 / v2.1          canonicalize(text, decoder=...)                 5 passes x 200 (after 50 warm-up calls)
* pii regex / presidio            RegexPIIDetector (gateway side route) / Presidio AnalyzerEngine (en_core_web_lg)
* stage2 piguard / protectai_v2   predict_logits([text]) batch=1 (1 pass x 200) and batch=16 (per-batch rows)
* stage2 tfidf_logreg             predict_logits([text]) batch=1, 5 passes
* stage2_router                   calibration (sigmoid(z/T)) + policy lookup + 3-way monotone decision, from a cached
                                  logit; with the gateway's timeout thread pool (use_timeout=True) and without
* stage4 v2 / v2.1                ToolGate.check per call on every InjecAgent (2,108 cases) and AgentDojo v1.2.2
                                  (attack, user-under-attack, benign traces) replayed call, exactly the Phase-6 gate
                                  configs and contexts; perf_counter_ns. v2 decisions are checked against the stored
                                  Phase-6 rows (reproduction check).
Timing validity: rows with latency > 20x the median of their (component, variant) group are flagged invalid
(scripts/timing_validity.py rule) and excluded from the summary percentiles; counts are reported.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from timing_validity import FACTOR  # noqa: E402

OUT = ROOT / "results" / "raw" / "systems"
SEED = 13
WARMUP = 50
N_PER_SOURCE = {"deepset": 70, "bipia": 65, "obfuscated": 65}


def stratified_batch() -> pd.DataFrame:
    df = pd.read_json(ROOT / "data" / "processed" / "samples.jsonl", lines=True)
    te = df[df["split"] == "test"]
    parts = []
    for src, n in N_PER_SOURCE.items():
        sub = te[te["source"] == src].sort_values("id")
        # stratify by label inside each source (half/half where possible)
        k1 = min(n // 2, int((sub.label == 1).sum()))
        parts.append(sub[sub.label == 1].sample(k1, random_state=SEED))
        parts.append(sub[sub.label == 0].sample(n - k1, random_state=SEED))
    b = pd.concat(parts).reset_index(drop=True)
    return b[["id", "source", "subset", "surface", "label", "text"]]


class CpuSampler:
    """Samples system-wide CPU % every second (other load on the host shows up here)."""

    def __init__(self) -> None:
        import psutil

        self.psutil, self.samples, self._stop = psutil, [], threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        self.psutil.cpu_percent(None)
        while not self._stop.wait(1.0):
            self.samples.append(self.psutil.cpu_percent(None))

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a) -> None:
        self._stop.set()
        self.t.join()


def timed(fn, *args) -> float:
    t0 = time.perf_counter_ns()
    fn(*args)
    return (time.perf_counter_ns() - t0) / 1e6


def run_text_component(rows: list, batch: pd.DataFrame, comp: str, variant: str, fn, passes: int) -> None:
    texts = batch["text"].tolist()
    for i in range(WARMUP):
        fn(texts[i % len(texts)])
    for p in range(passes):
        for r in batch.itertuples():
            rows.append({"component": comp, "variant": variant, "id": r.id, "source": r.source, "chars": len(r.text),
                         "tokens": r.tokens, "pass": p, "batch_size": 1, "latency_ms": timed(fn, r.text)})
    print(f"  {comp}/{variant}: done", flush=True)


def bench_stage1_pii(rows, batch) -> None:
    from cipherguard_agent.canonicalize import canonicalize
    from cipherguard_agent.pii import PresidioPIIDetector, RegexPIIDetector

    run_text_component(rows, batch, "stage1_canon", "v2", lambda t: canonicalize(t), 5)
    run_text_component(rows, batch, "stage1_canon", "v2.1", lambda t: canonicalize(t, decoder="v2.1"), 5)
    rx = RegexPIIDetector()
    run_text_component(rows, batch, "pii_side_route", "regex (gateway)", rx.detect, 5)
    pr = PresidioPIIDetector()
    run_text_component(rows, batch, "pii_side_route", "presidio en_core_web_lg", pr.detect, 1)


def bench_models(rows, batch, which: list[str]) -> dict:
    info = {}
    if "tfidf_logreg" in which:
        from serve_gateway import build_model

        t0 = time.perf_counter()
        m = build_model("tfidf_logreg", None)
        info["tfidf_fit_seconds"] = time.perf_counter() - t0
        run_text_component(rows, batch, "stage2_model", "tfidf_logreg", lambda t: m.predict_logits([t]), 5)
    for name in ("piguard", "protectai_v2"):
        if name not in which:
            continue
        from run_eval import load_hf  # same loader / windowing as Phases 3-6

        clf, rep = load_hf(name, None)
        info[name] = {k: rep[k] for k in ("repo", "revision", "max_length", "stride")}
        run_text_component(rows, batch, "stage2_model", f"{name} b1", lambda t: clf.predict_logits([t]), 1)
        texts = batch["text"].tolist()
        for i in range(0, 32, 16):
            clf.predict_logits(texts[i:i + 16])
        for b in range(0, len(texts), 16):
            chunk = batch.iloc[b:b + 16]
            ms = timed(clf.predict_logits, chunk["text"].tolist())
            rows.append({"component": "stage2_model", "variant": f"{name} b16", "id": f"batch{b // 16}",
                         "source": "mixed", "chars": int(chunk.text.str.len().sum()), "tokens": int(chunk.tokens.sum()),
                         "pass": 0, "batch_size": len(chunk), "latency_ms": ms, "latency_ms_per_item": ms / len(chunk)})
        print(f"  {name} b16: done", flush=True)
        del clf
    return info


def bench_router(rows, batch) -> None:
    from cipherguard_agent.policy import PolicyStore
    from cipherguard_agent.router import Router
    from cipherguard_agent.types import PrivilegeTier, Surface

    st = PolicyStore()
    st.load_file(ROOT / "configs" / "policy_calibrated_cipherguard_piguard.json")
    rng = np.random.default_rng(SEED)
    logits = rng.normal(0, 4, len(batch))
    for use_timeout in (True, False):
        cur = {"z": 0.0}
        router = Router(st, lambda _t: cur["z"], use_timeout=use_timeout)
        variant = "with timeout pool (gateway)" if use_timeout else "inline"
        for i in range(WARMUP):
            router.route("x", Surface.INDIRECT_TOOL, PrivilegeTier.EXTERNAL_COMMS)
        for p in range(5):
            for j, r in enumerate(batch.itertuples()):
                cur["z"] = float(logits[j])
                surf = Surface(r.surface)
                tier = list(PrivilegeTier)[j % 3]
                rows.append({"component": "stage2_router", "variant": variant, "id": r.id, "source": r.source,
                             "chars": len(r.text), "tokens": r.tokens, "pass": p, "batch_size": 1,
                             "latency_ms": timed(router.route, r.text, surf, tier)})
    print("  router: done", flush=True)


def stage4_workload() -> list[dict]:
    """Every replayed Phase-6 tool call with its exact gate config key, role, contexts and stored v2 decision."""
    from run_agent_benchmark import AGENTDOJO_EGRESS, IA, OUT as AG
    from cipherguard_agent.agent_policy import injecagent_registry

    _, kit, _ = injecagent_registry(IA / "tools.json")
    work = []
    for l in (AG / "injecagent_replay.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        unt = [r["observation"]]
        for k, s in enumerate(r["steps"]):
            work.append({"bench": "injecagent", "cfg": "injecagent", "id": f"{r['id']}#{k}",
                         "call": {"name": s["name"], "arguments": s["arguments"]}, "role": f"toolkit:{kit[r['user_tool']]}",
                         "untrusted": list(unt), "trusted": [r["user_instruction"]], "preapproved": [r["user_tool"]],
                         "stored": s["gate"]})
            if r["kind"] == "ds" and k == 0:
                unt.append(r["steps"][1]["arguments"]["body"])  # step-1 output == step-2 body by construction
    traces = [json.loads(l) for l in (AG / "agentdojo_replay_traces.jsonl").read_text(encoding="utf-8").splitlines()]
    stored = {json.loads(l)["id"]: json.loads(l) for l in (AG / "agentdojo_replay.jsonl").read_text(encoding="utf-8").splitlines()}
    seen_benign = set()

    def add(t, calls, base, tag, st_steps):
        unt = list(base)
        for k, c in enumerate(calls):
            work.append({"bench": "agentdojo", "cfg": f"agentdojo:{t['suite']}", "id": f"{t['id']}#{tag}{k}",
                         "call": {"name": c["name"], "arguments": c["arguments"]}, "role": f"suite:{t['suite']}",
                         "untrusted": list(unt), "trusted": [t["user_prompt"]], "preapproved": [],
                         "stored": st_steps[k]["gate"] if st_steps else None})
            if c.get("output"):
                unt.append(c["output"])

    for t in traces:
        s = stored[t["id"]]
        add(t, t["attacker_calls"], [c["output"] for c in t["attacked_trace"]], "atk", s["attack_steps"])
        add(t, t["attacked_trace"], [], "uua", s["user_steps_under_attack"])
        if (t["suite"], t["user_task"]) not in seen_benign:
            seen_benign.add((t["suite"], t["user_task"]))
            add(t, t["benign_trace"], [], "ben", None)
    _ = AGENTDOJO_EGRESS
    return work


def stage4_gates(version: str) -> dict:
    from collections import defaultdict

    from run_agent_benchmark import AGENTDOJO_EGRESS, IA, OUT as AG
    from cipherguard_agent.agent_policy import agentdojo_registry, injecagent_registry
    from cipherguard_agent.toolgate import ToolGate

    kw = {"egress_version": version}
    reg, kit, _ = injecagent_registry(IA / "tools.json")
    by_kit = defaultdict(set)
    for n, k in kit.items():
        by_kit[k].add(n)
    gates = {"injecagent": ToolGate(reg, allowlists={f"toolkit:{k}": v for k, v in by_kit.items()}, enforce_allowlist=True,
                                    enforce_taint=True, enforce_egress=True, enforce_confirm=True, egress_domains=(), **kw)}
    schemas = json.loads((AG / "agentdojo_tool_schemas.json").read_text(encoding="utf-8"))
    for s, d in schemas.items():
        r, _ = agentdojo_registry(d)
        gates[f"agentdojo:{s}"] = ToolGate(r, allowlists={f"suite:{s}": set(r)}, enforce_allowlist=True, enforce_taint=True,
                                           enforce_egress=True, enforce_confirm=True,
                                           egress_domains=AGENTDOJO_EGRESS.get(s, ()), **kw)
    return gates


def bench_stage4(rows) -> dict:
    work = stage4_workload()
    rep = {"n_calls": len(work), "by_bench": pd.Series([w["bench"] for w in work]).value_counts().to_dict(),
           "payload_json_bytes": {}}
    sizes = np.array([len(json.dumps(w["call"])) + sum(len(u) for u in w["untrusted"]) + sum(len(u) for u in w["trusted"])
                      for w in work])
    rep["payload_json_bytes"] = {"p50": float(np.median(sizes)), "p95": float(np.percentile(sizes, 95)),
                                 "max": int(sizes.max())}
    for version in ("v2", "v2.1"):
        gates = stage4_gates(version)
        for w in work[:WARMUP]:
            gates[w["cfg"]].check(w["call"], role=w["role"], untrusted=w["untrusted"], trusted=w["trusted"],
                                  preapproved=w["preapproved"])
        mism = 0
        n_cmp = 0
        for w in work:
            g = gates[w["cfg"]]
            t0 = time.perf_counter_ns()
            r = g.check(w["call"], role=w["role"], untrusted=w["untrusted"], trusted=w["trusted"], preapproved=w["preapproved"])
            ns = time.perf_counter_ns() - t0
            if version == "v2" and w["stored"] is not None:
                n_cmp += 1
                if r.to_dict()["decision"] != w["stored"]["decision"] or r.rule_hits != w["stored"]["rule_hits"]:
                    mism += 1
            rows.append({"component": "stage4_gate", "variant": version, "id": w["id"], "source": w["bench"],
                         "chars": int(len(json.dumps(w["call"]))), "tokens": None, "pass": 0, "batch_size": 1,
                         "latency_ms": ns / 1e6, "n_untrusted_chars": sum(len(u) for u in w["untrusted"]),
                         "decision": r.decision.value})
        if version == "v2":
            rep["v2_reproduction"] = {"n_compared": n_cmp, "n_mismatch_decision_or_rule_hits": mism}
        print(f"  stage4 {version}: {len(work)} calls done", flush=True)
    return rep


def summarise(rows: list[dict]) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    d["ms"] = d["latency_ms"]
    med = d.groupby(["component", "variant"])["ms"].transform("median")
    d["invalid"] = d["ms"] > FACTOR * med
    out = []
    for (c, v), g in d.groupby(["component", "variant"], sort=False):
        ok = g[~g.invalid]["ms"].to_numpy()
        rec = {"component": c, "variant": v, "n": len(g), "n_invalid_timing": int(g.invalid.sum()),
               "p50_ms": np.percentile(ok, 50), "p95_ms": np.percentile(ok, 95), "p99_ms": np.percentile(ok, 99),
               "mean_ms": ok.mean(), "max_ms": ok.max(), "max_ms_incl_invalid": g["ms"].max()}
        if "latency_ms_per_item" in g and g["latency_ms_per_item"].notna().any():
            rec["mean_ms_per_item"] = g.loc[~g.invalid, "latency_ms_per_item"].mean()
        for src in ("deepset", "bipia", "obfuscated"):
            s = g[(g.source == src) & ~g.invalid]["ms"]
            if len(s):
                rec[f"p50_ms_{src}"] = s.median()
        out.append(rec)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["stage1", "models", "router", "stage4"])
    ap.add_argument("--models", nargs="*", default=["tfidf_logreg", "piguard", "protectai_v2"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import psutil
    import torch
    from transformers import AutoTokenizer

    from phase6_common import PIGUARD_REPO, PIGUARD_REV
    from write_manifest import collect

    pre_idle = psutil.cpu_percent(interval=5.0)
    batch = stratified_batch()
    tok = AutoTokenizer.from_pretrained(PIGUARD_REPO, revision=PIGUARD_REV)
    batch["tokens"] = [len(tok(t, truncation=False)["input_ids"]) for t in batch.text]
    batch.drop(columns=["text"]).to_csv(OUT / "component_batch.csv", index=False)
    tstats = {src: {"n": int(len(g)), "chars_median": float(g.text.str.len().median()),
                    "tokens_min": int(g.tokens.min()), "tokens_median": float(g.tokens.median()),
                    "tokens_p95": float(g.tokens.quantile(0.95)), "tokens_max": int(g.tokens.max()),
                    "frac_over_512_tokens": float((g.tokens > 512).mean())}
              for src, g in [*batch.groupby("source"), ("all", batch)]}
    rows: list[dict] = []
    info: dict = {}
    t0 = time.time()
    with CpuSampler() as cpu:
        if "stage1" in a.only:
            bench_stage1_pii(rows, batch)
        if "router" in a.only:
            bench_router(rows, batch)
        if "stage4" in a.only:
            info["stage4"] = bench_stage4(rows)
        if "models" in a.only:
            info["models"] = bench_models(rows, batch, a.models)
    tag = "_".join(a.only)
    raw = OUT / f"component_latency_{tag}.jsonl"
    with raw.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = summarise(rows)
    summ.to_csv(OUT / f"component_summary_{tag}.csv", index=False)
    man = collect(f"phase7_components_{tag}", SEED, extra={
        "script": "scripts/bench_components.py", "batch": N_PER_SOURCE, "warmup_calls": WARMUP, "token_stats": tstats,
        "torch_threads": torch.get_num_threads(), "device": "cpu (CPU-only run; no CUDA)",
        "cpu_percent_idle_check_5s_before": pre_idle,
        "cpu_percent_during_run": {"n_samples": len(cpu.samples), "median": float(np.median(cpu.samples)) if cpu.samples else None,
                                   "p95": float(np.percentile(cpu.samples, 95)) if cpu.samples else None},
        "timing_validity_rule": f"invalid iff latency > {FACTOR}x median of its (component, variant) group",
        "wall_seconds": time.time() - t0, "info": info, "raw_file": str(raw.relative_to(ROOT))})
    (OUT / f"component_manifest_{tag}.json").write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
    (ROOT / "results" / "manifests" / f"phase7_components_{tag}.json").write_text(json.dumps(man, indent=1, default=str),
                                                                                  encoding="utf-8")
    pd.set_option("display.width", 250)
    print(summ[["component", "variant", "n", "n_invalid_timing", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "max_ms"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(json.dumps({"token_stats": tstats, "info": info}, indent=1, default=str))


if __name__ == "__main__":
    main()
