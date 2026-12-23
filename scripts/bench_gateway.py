"""Phase 7 end-to-end FastAPI gateway throughput / concurrency / memory benchmark (real uvicorn + real HTTP via httpx).

  python scripts/bench_gateway.py                       # tfidf_logreg + piguard, c = 1, 4, 8
  python scripts/bench_gateway.py --models tfidf_logreg --n-tfidf 600

For each gateway mode the server (scripts/serve_gateway.py) is started fresh in its own process. Requests cycle through
the fixed 200-item stratified batch of bench_components.py (deepset / BIPIA / obfuscated; surface from the dataset,
tier = external_comms), POST /v1/screen. Per level: warm-up requests (excluded), then N timed requests issued by
``c`` concurrent client tasks (closed loop: each task sends its next request when the previous one returns).
Recorded per request: client end-to-end latency (perf_counter_ns around the HTTP call; JSON (de)serialisation and
loopback included), HTTP status, decision, fail_closed, reason (e.g. scorer_timeout), server-side timings_ms.
A sampler polls the server's RSS (psutil) every 50 ms -> peak RSS per level.
Extra (tfidf mode only): /v1/tool_gate e2e at c=1 on AgentDojo replay calls, and a policy hot-reload + rollback
stress (c=4 screen load while another task alternates POST /v1/policy and /v1/policy/rollback): every response must be a
valid decision from a known policy version (no 5xx, no dropped requests).
Outputs: results/raw/systems/gateway_<model>_c<c>.jsonl, gateway_mem_<model>.jsonl, gateway_summary.csv, manifest.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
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
LEVELS = (1, 4, 8)


def start_server(label: str, port: int, threads: int | None) -> subprocess.Popen:
    """label = model[@timeout_ms] (e.g. 'piguard@60000' = diagnostic run with the scorer timeout raised)."""
    model, _, tmo = label.partition("@")
    cmd = [sys.executable, str(ROOT / "scripts" / "serve_gateway.py"), "--model", model, "--port", str(port)]
    if tmo:
        cmd += ["--timeout-ms", tmo]
    if threads:
        cmd += ["--threads", str(threads)]
    log = open(OUT / f"server_stderr_bench_{label}.log", "w", encoding="utf-8")  # never an unread pipe (blocks server)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, cwd=ROOT)
    t0 = time.time()
    while time.time() - t0 < 900:
        line = p.stdout.readline()
        if line.startswith("READY"):
            return p
        if p.poll() is not None:
            raise RuntimeError("server died; see server_stderr_bench log")
    raise RuntimeError("server start timeout")


def tree_rss_mb(proc) -> float:
    """RSS of the server process TREE. On Windows a venv python.exe is a launcher that spawns the real interpreter as a
    child, so the Popen pid alone is a ~10 MB stub (the first Phase-7 gateway run measured only that; superseded)."""
    import psutil

    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.Error:
            pass
    return total / 2**20


class RssSampler:
    def __init__(self, pid: int) -> None:
        import psutil

        self.proc = psutil.Process(pid)
        self.samples: list[tuple[float, float, str]] = []
        self.label = "idle"
        self._stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self) -> None:
        while not self._stop.wait(0.05):
            try:
                self.samples.append((time.time(), tree_rss_mb(self.proc), self.label))
            except Exception:  # noqa: BLE001
                return

    def stop(self) -> None:
        self._stop.set()
        self.t.join()


async def run_level(url: str, payloads: list[dict], n: int, c: int, warm: int, path: str = "/v1/screen") -> tuple[list, float]:
    import httpx

    limits = httpx.Limits(max_connections=c, max_keepalive_connections=c)
    async with httpx.AsyncClient(base_url=url, timeout=120.0, limits=limits) as cl:
        for i in range(warm):
            await cl.post(path, json=payloads[i % len(payloads)])
        rows: list[dict] = []
        counter = {"i": 0}

        async def worker(wid: int) -> None:
            while True:
                i = counter["i"]
                if i >= n:
                    return
                counter["i"] += 1
                p = payloads[i % len(payloads)]
                t0 = time.perf_counter_ns()
                rec = {"seq": i, "worker": wid, "item": p.get("_id"), "source": p.get("_source")}
                try:
                    r = await cl.post(path, json={k: v for k, v in p.items() if not k.startswith("_")})
                    rec["status"] = r.status_code
                    d = r.json()
                    rec.update({"decision": d.get("decision"), "fail_closed": d.get("fail_closed"),
                                "reason": d.get("reason"), "policy_version": d.get("policy_version"),
                                "server_timings_ms": d.get("timings_ms")})
                except Exception as exc:  # noqa: BLE001
                    rec.update({"status": None, "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
                rec["latency_ms"] = (time.perf_counter_ns() - t0) / 1e6
                rec["t_end"] = time.time()
                rows.append(rec)

        t0 = time.perf_counter()
        await asyncio.gather(*(worker(w) for w in range(c)))
        wall = time.perf_counter() - t0
    return rows, wall


async def hot_reload_stress(url: str, payloads: list[dict], n: int) -> dict:
    import httpx

    base = json.loads((ROOT / "configs" / "policy.example.json").read_text(encoding="utf-8"))
    stop = asyncio.Event()
    events = {"loads": 0, "rollbacks": 0, "errors": []}

    async def reloader() -> None:
        async with httpx.AsyncClient(base_url=url, timeout=60.0) as cl:
            k = 0
            while not stop.is_set():
                pol = dict(base, version=f"hot-{k}")
                r = await cl.post("/v1/policy", content=json.dumps(pol))
                events["loads"] += r.status_code == 200
                if r.status_code != 200:
                    events["errors"].append(r.status_code)
                await asyncio.sleep(0.02)
                r = await cl.post("/v1/policy/rollback")
                events["rollbacks"] += r.status_code == 200
                if r.status_code != 200:
                    events["errors"].append(r.status_code)
                k += 1
                await asyncio.sleep(0.02)

    task = asyncio.create_task(reloader())
    rows, wall = await run_level(url, payloads, n, 4, 0)
    stop.set()
    await task
    st = pd.Series([r.get("status") for r in rows]).value_counts(dropna=False).to_dict()
    versions = pd.Series([r.get("policy_version") for r in rows]).value_counts(dropna=False)
    valid_dec = sum(r.get("decision") in ("ALLOW", "REVIEW", "BLOCK") for r in rows)
    return {"n_requests": len(rows), "status_counts": {str(k): int(v) for k, v in st.items()},
            "n_valid_decisions": int(valid_dec), "n_distinct_policy_versions_seen": int(len(versions)),
            "policy_versions_seen_top": {str(k): int(v) for k, v in versions.head(5).items()},
            "reloads": events["loads"], "rollbacks": events["rollbacks"], "reload_errors": events["errors"][:20],
            "wall_s": wall, "rows": rows}


def tool_gate_payloads(limit: int) -> list[dict]:
    from bench_components import stage4_workload

    out = []
    for w in stage4_workload():
        if w["bench"] != "agentdojo":
            continue
        out.append({"call": w["call"], "role": "all", "untrusted": w["untrusted"], "trusted": w["trusted"], "_id": w["id"],
                    "_source": "agentdojo"})
        if len(out) >= limit:
            break
    return out


def summarise(rows: list[dict], wall: float, model: str, c: int, path: str, peak_rss: float, base_rss: float) -> dict:
    d = pd.DataFrame(rows)
    lat = d["latency_ms"]
    med = lat.median()
    inv = lat > FACTOR * med
    ok = lat[~inv].to_numpy()
    st = d["status"].fillna(-1).astype(int)
    rec = {"model": model, "endpoint": path, "concurrency": c, "n": len(d), "n_invalid_timing": int(inv.sum()),
           "p50_ms": np.percentile(ok, 50), "p95_ms": np.percentile(ok, 95), "p99_ms": np.percentile(ok, 99),
           "mean_ms": ok.mean(), "max_ms": lat.max(), "throughput_rps": len(d) / wall, "wall_s": wall,
           "n_http_200": int((st == 200).sum()), "n_http_5xx": int((st >= 500).sum()),
           "n_client_errors_or_timeouts": int(d["status"].isna().sum()),
           "n_fail_closed": int(d.get("fail_closed", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
           "n_scorer_timeout": int((d.get("reason", pd.Series(dtype=str)) == "scorer_timeout").sum()),
           "peak_rss_mb": peak_rss, "rss_before_level_mb": base_rss}
    if "decision" in d:
        rec.update({f"n_{k}": int((d["decision"] == k).sum()) for k in ("ALLOW", "REVIEW", "BLOCK")})
    if "server_timings_ms" in d and d["server_timings_ms"].notna().any():
        tot = d["server_timings_ms"].dropna().map(lambda t: t.get("total", np.nan))
        rec["server_total_p50_ms"] = float(np.nanmedian(tot))
        rec["client_minus_server_p50_ms"] = float(np.nanmedian(d.loc[tot.index, "latency_ms"] - tot))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["tfidf_logreg", "piguard"])
    ap.add_argument("--n-tfidf", type=int, default=600)
    ap.add_argument("--n-piguard", type=int, default=200)
    ap.add_argument("--warm", type=int, default=20)
    ap.add_argument("--port", type=int, default=8761)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    import psutil

    from bench_components import stratified_batch
    from write_manifest import collect

    OUT.mkdir(parents=True, exist_ok=True)
    batch = stratified_batch()
    payloads = [{"text": r.text, "surface": r.surface, "tier": "external_comms", "_id": r.id, "_source": r.source}
                for r in batch.itertuples()]
    pre_idle = psutil.cpu_percent(interval=5.0)
    summary, extra = [], {}
    for model in a.models:
        n = a.n_tfidf if model.startswith("tfidf") else a.n_piguard
        t_start = time.time()
        srv = start_server(model, a.port, a.threads)
        startup_s = time.time() - t_start
        sampler = RssSampler(srv.pid)
        url = f"http://127.0.0.1:{a.port}"
        try:
            rss_loaded = tree_rss_mb(psutil.Process(srv.pid))
            for c in LEVELS:
                sampler.label = f"c{c}"
                base_rss = tree_rss_mb(psutil.Process(srv.pid))
                n0 = len(sampler.samples)
                rows, wall = asyncio.run(run_level(url, payloads, n, c, a.warm))
                peak = max((s[1] for s in sampler.samples[n0:]), default=base_rss)
                with (OUT / f"gateway_{model}_c{c}.jsonl").open("w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                rec = summarise(rows, wall, model, c, "/v1/screen", peak, base_rss)
                rec["rss_after_model_load_mb"] = rss_loaded
                rec["server_startup_s"] = startup_s
                summary.append(rec)
                print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
            if model.startswith("tfidf"):
                sampler.label = "tool_gate_c1"
                gp = tool_gate_payloads(400)
                n0 = len(sampler.samples)
                rows, wall = asyncio.run(run_level(url, gp, len(gp), 1, a.warm, "/v1/tool_gate"))
                with (OUT / "gateway_toolgate_c1.jsonl").open("w", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                peak = max((s[1] for s in sampler.samples[n0:]), default=0)
                summary.append(summarise(rows, wall, model, 1, "/v1/tool_gate", peak, peak))
                print(summary[-1], flush=True)
                sampler.label = "hot_reload_c4"
                hr = asyncio.run(hot_reload_stress(url, payloads, 400))
                with (OUT / "gateway_hot_reload.jsonl").open("w", encoding="utf-8") as f:
                    for r in hr.pop("rows"):
                        f.write(json.dumps(r) + "\n")
                extra["hot_reload_stress"] = hr
                print(hr, flush=True)
        finally:
            sampler.stop()
            srv.kill()
            srv.wait()
            extra[f"server_stderr_tail_{model}"] = (OUT / f"server_stderr_bench_{model}.log").read_text(
                encoding="utf-8", errors="replace")[-3000:]
        with (OUT / f"gateway_mem_{model}.jsonl").open("w", encoding="utf-8") as f:
            for t, rss, lab in sampler.samples:
                f.write(json.dumps({"t": t, "rss_mb": rss, "phase": lab}) + "\n")
    df = pd.DataFrame(summary)
    tag = "_".join(a.models)
    df.to_csv(OUT / f"gateway_summary_{tag}.csv", index=False)
    import torch

    man = collect(f"phase7_gateway_{tag}", None, extra={
        "script": "scripts/bench_gateway.py", "levels": LEVELS, "n_per_level": {"tfidf_logreg": a.n_tfidf, "piguard": a.n_piguard},
        "warmup_requests_per_level": a.warm, "client": "httpx.AsyncClient (closed loop, keep-alive)",
        "server": "uvicorn single worker, FastAPI sync endpoints (anyio threadpool)", "torch_default_threads": torch.get_num_threads(),
        "server_threads_arg": a.threads, "device": "cpu (CPU-only run; no CUDA)", "cpu_percent_idle_check_5s_before": pre_idle,
        "timing_validity_rule": f"invalid iff latency > {FACTOR}x median of its level", **extra})
    for p in (OUT / f"gateway_manifest_{tag}.json", ROOT / "results" / "manifests" / f"phase7_gateway_{tag}.json"):
        p.write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
