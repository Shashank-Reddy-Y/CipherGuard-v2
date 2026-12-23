"""Phase 7 tables, generated ONLY from results/raw/ (writes results/raw/systems/phase7_tables.md and prints it).

  python scripts/report_phase7.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYS = ROOT / "results" / "raw" / "systems"
ATT = ROOT / "results" / "raw" / "attribution"


def f(x, nd=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    if isinstance(x, (int,)) or (isinstance(x, float) and x.is_integer() and abs(x) > 999):
        return f"{int(x):,}"
    return f"{x:.{nd}f}"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(out)


def components() -> str:
    parts = sorted(SYS.glob("component_summary_*.csv"))
    if not parts:
        return "_no component summaries yet_\n"
    d = pd.concat([pd.read_csv(p).assign(file=p.name) for p in parts])
    rows = []
    for r in d.itertuples():
        rows.append({"component": r.component, "variant": r.variant, "n": int(r.n), "invalid": int(r.n_invalid_timing),
                     "p50 ms": f(r.p50_ms), "p95 ms": f(r.p95_ms), "p99 ms": f(r.p99_ms), "mean ms": f(r.mean_ms),
                     "max ms": f(r.max_ms),
                     "p50 deepset / bipia / obf": " / ".join(f(getattr(r, f"p50_ms_{s}", None), 2)
                                                             for s in ("deepset", "bipia", "obfuscated")),
                     "source": r.file})
    s = md(pd.DataFrame(rows)) + "\n"
    mans = sorted(SYS.glob("component_manifest_*.json"))
    for m in mans:
        j = json.loads(m.read_text(encoding="utf-8"))
        hw = j["hardware"]
        s += (f"\n`{m.name}`: git `{j['git_sha']}`, {hw.get('cpu_name')}, {hw['logical_cores']} logical cores, "
              f"{hw['ram_gb']} GB RAM, {hw['os']}, Python {j['python'].split()[0]}, torch {hw.get('torch')} "
              f"({j.get('torch_threads')} threads), {j.get('device')}; idle-check CPU {j.get('cpu_percent_idle_check_5s_before')} %, "
              f"during run median {j.get('cpu_percent_during_run', {}).get('median')} %.")
        if "token_stats" in j:
            s += "\n\nToken lengths (PIGuard tokenizer, no truncation):\n\n" + md(pd.DataFrame(j["token_stats"]).T.reset_index()
                                                                                  .rename(columns={"index": "source"})) + "\n"
        st4 = j.get("info", {}).get("stage4")
        if st4:
            s += f"\nStage 4 workload: {st4['n_calls']} calls {st4['by_bench']}; payload bytes {st4['payload_json_bytes']}; " \
                 f"v2 reproduction of stored Phase-6 decisions+rule_hits: {st4.get('v2_reproduction')}.\n"
    return s


def stage3() -> str:
    rows = []
    p = ATT / "pareto_tfidf_logreg_summary.csv"
    if p.exists():
        d = pd.read_csv(p)
        for r in d[(d.method == "guided_beam") & (d.budget_cap == 6) & (d.budget_beam == 5.0)].itertuples():
            rows.append({"model": "tfidf_logreg (CPU)", "config": f"{r.method} cap {r.budget_cap} beam {int(r.budget_beam)}",
                         "n": r.n, "invalid": r.n_latency_invalid, "p50 ms": f(r.p50_latency_ms, 1),
                         "p95 ms": f(r.p95_latency_ms, 1), "mean evals": f(r.mean_n_evals, 1), "source": p.name})
    b = ATT / "batching_audit_summary.json"
    if b.exists():
        j = json.loads(b.read_text())
        for k in ("batched", "unbatched"):
            rows.append({"model": f"{j['model']} (CPU)", "config": f"guided_beam cap {j['cap']} beam {j['beam']} {k}",
                         "n": j["n"], "invalid": "see timing_validity.json", "p50 ms": f(j["p50_ms"][k], 0),
                         "p95 ms": f(j["p95_ms"][k], 0), "mean evals": f(j["mean_n_evals"], 1), "source": b.name})
    for g in sorted(ATT.glob("*gpu_t4*")):
        rows.append({"model": "GPU T4", "config": g.name, "n": "", "invalid": "", "p50 ms": "", "p95 ms": "",
                     "mean evals": "", "source": g.name})
    s = md(pd.DataFrame(rows)) + "\n" if rows else "_none_\n"
    if not list(ATT.glob("*gpu_t4*")):
        s += "\nColab cell F (`pareto_piguard_gpu_t4*`, `batching_audit_gpu_t4*`): **[PENDING_COLAB_RUN]** (no files).\n"
    return s


def gateway() -> str:
    parts = sorted(SYS.glob("gateway_summary_*.csv"))
    if not parts:
        return "_no gateway summaries yet_\n"
    d = pd.concat([pd.read_csv(p) for p in parts])
    rows = []
    for r in d.itertuples():
        rows.append({"mode": r.model, "endpoint": r.endpoint, "c": r.concurrency, "n": r.n, "invalid": r.n_invalid_timing,
                     "p50 ms": f(r.p50_ms, 1), "p95 ms": f(r.p95_ms, 1), "p99 ms": f(r.p99_ms, 1), "mean ms": f(r.mean_ms, 1),
                     "max ms": f(r.max_ms, 1), "req/s": f(r.throughput_rps, 2), "5xx": r.n_http_5xx,
                     "client err": r.n_client_errors_or_timeouts, "fail-closed": r.n_fail_closed,
                     "scorer_timeout": r.n_scorer_timeout, "peak RSS MB": f(r.peak_rss_mb, 0)})
    s = md(pd.DataFrame(rows)) + "\n"
    for m in sorted(SYS.glob("gateway_manifest_*.json")):
        j = json.loads(m.read_text(encoding="utf-8"))
        hr = j.get("hot_reload_stress")
        if hr:
            s += f"\nHot-reload stress (`{m.name}`): {json.dumps(hr)}\n"
        s += f"\n`{m.name}`: git `{j['git_sha']}`, idle-check CPU {j.get('cpu_percent_idle_check_5s_before')} %.\n"
    return s


def fuzz() -> str:
    p = SYS / "fuzz_report.json"
    if not p.exists():
        return "_no fuzz report yet_\n"
    j = json.loads(p.read_text(encoding="utf-8"))
    rows = []
    for tag, t in j["tags"].items():
        for cat, c in t["outcomes_by_category"].items():
            rows.append({"run": tag, "category": cat, "cases": sum(c.values()), **{k: c.get(k, 0) for k in
                         ("ok", "timeout", "skipped", "crash", "server_hang", "bypass", "unexpected")}})
    s = md(pd.DataFrame(rows)) + "\n"
    for tag, t in j["tags"].items():
        sc = pd.DataFrame(t["redos_scaling"])
        if len(sc):
            bad = sc[sc.apply(lambda r: any(str(v) in ("timeout", "skipped") for v in r.values), axis=1)]
            s += f"\nReDoS groups with timeouts ({tag}): {len(bad)}/{len(sc)}\n"
            if len(bad):
                s += md(bad.fillna("–")) + "\n"
            s += f"\nMax growth exponent 10k->100k ({tag}): " + (
                f"{sc['exp_10k_100k'].max():.2f}" if "exp_10k_100k" in sc else "–") + \
                f"; 100k->1M: " + (f"{sc['exp_100k_1000k'].max():.2f}" if "exp_100k_1000k" in sc else "–") + "\n"
    return s


def main() -> None:
    txt = ("# Phase 7 tables (generated by scripts/report_phase7.py from results/raw/ only)\n\n"
           "## Component latency (CPU)\n\n" + components() + "\n## Stage 3 attribution latency (Phase 5 files, not re-run)\n\n"
           + stage3() + "\n## FastAPI gateway end-to-end\n\n" + gateway() + "\n## Fuzz / ReDoS\n\n" + fuzz())
    (SYS / "phase7_tables.md").write_text(txt, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
