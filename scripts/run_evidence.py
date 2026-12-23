"""Phase 8 evidence driver (what `make analysis|tables|figures|evidence` call).

analysis : re-run the unified Phase 4/4.5 analysis iff any detector preds file (e.g. a Colab
           prompt_guard_2_*.jsonl / judge_qwen2.5-*.jsonl drop) is newer than results/raw/metrics/summary_main.csv
tables   : analysis (if stale) + scripts/make_tables.py
figures  : analysis (if stale) + scripts/make_figures.py
evidence : tables + figures

Usage:  python scripts/run_evidence.py {analysis,tables,figures,evidence} [--force-analysis]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREDS = ROOT / "results" / "raw" / "preds"
SUMMARY = ROOT / "results" / "raw" / "metrics" / "summary_main.csv"


def run(*args: str) -> None:
    print(f"[run] {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def stale_preds() -> list[str]:
    if not SUMMARY.exists():
        return ["<summary_main.csv missing>"]
    t = SUMMARY.stat().st_mtime
    return sorted(p.name for p in PREDS.glob("*.jsonl") if p.name != "pii_presidio.jsonl" and p.stat().st_mtime > t)


def analysis(force: bool) -> None:
    newer = stale_preds()
    if not newer and not force:
        print("[analysis] up to date (no preds/*.jsonl newer than summary_main.csv)")
        return
    print(f"[analysis] re-running unified analysis; newer inputs: {newer or ['--force-analysis']}")
    run("scripts/run_eval.py", "analyze")
    run("scripts/report_phase45.py")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["analysis", "tables", "figures", "evidence"])
    ap.add_argument("--force-analysis", action="store_true")
    a = ap.parse_args()
    analysis(a.force_analysis)
    if a.target in ("tables", "evidence"):
        run("scripts/make_tables.py")
    if a.target in ("figures", "evidence"):
        run("scripts/make_figures.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
