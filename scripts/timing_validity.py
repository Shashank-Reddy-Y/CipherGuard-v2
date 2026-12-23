"""Timing-validity audit for every saved Phase 5 latency (writes results/raw/attribution/timing_validity.json).

Rule (fixed before looking at which items it excludes): an item's latency is INVALID if its ms-per-model-evaluation
exceeds 20x the median of its group (model, source, method, batched). Such values indicate OS suspension (laptop
sleep) or heavy CPU contention rather than the method's cost. Invalid items are excluded from latency tables
(p50/p95); flip / |Delta S| / %deleted are unaffected (deterministic). Run-level notes record known contention.

Known incidents (2026-12-22/23): (1) Modern Standby froze the downstream_pairs run ~10.5 h (one item invalid);
(2) a throw-away cost probe (not saved under results/raw) recorded 14,235 s for a 34-eval
item, i.e. a laptop sleep; it is excluded from everything by construction. The first TF-IDF LogReg sweep ran
concurrently with the 10k-bootstrap analysis and that probe; its latencies are superseded by a quiet re-run.

  python scripts/timing_validity.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ATT = ROOT / "results" / "raw" / "attribution"
FACTOR = 20.0


def audit(path: Path) -> dict:
    d = pd.read_json(path, lines=True, precise_float=True)
    if "latency_ms" not in d or "n_evals" not in d:
        return {}
    d["batched"] = d["batched"] if "batched" in d else True
    d["ms_per_eval"] = d.latency_ms / d.n_evals.clip(lower=1)
    keys = [k for k in ("model", "source", "method", "batched") if k in d]
    med = d.groupby(keys)["ms_per_eval"].transform("median")
    bad = d[d.ms_per_eval > FACTOR * med]
    return {"file": str(path.relative_to(ROOT)), "n_rows": len(d), "group_keys": keys, "n_invalid": len(bad),
            "invalid": [{"id": r.id, **{k: getattr(r, k) for k in keys}, "latency_ms": r.latency_ms,
                         "ms_per_eval": r.ms_per_eval, "group_median_ms_per_eval": float(med[i])}
                        for i, r in bad.iterrows()]}


def audit_downstream(path: Path) -> dict:
    """downstream_pairs.jsonl has no n_evals: normalise by prompt length (s per whitespace word), group (source, kind)."""
    d = pd.read_json(path, lines=True, precise_float=True)
    d = d[d.attribution_latency_ms > 0].copy()
    d["s_per_word"] = d.attribution_latency_ms / 1000 / d.original_prompt.str.split().str.len().clip(lower=1)
    med = d.groupby(["source", "kind"])["s_per_word"].transform("median")
    bad = d[d.s_per_word > FACTOR * med]
    return {"file": str(path.relative_to(ROOT)), "n_rows": len(d), "group_keys": ["source", "kind"],
            "normaliser": "seconds per whitespace word of original_prompt", "n_invalid": len(bad),
            "invalid": [{"id": r.id, "source": r.source, "kind": r.kind, "latency_ms": r.attribution_latency_ms,
                         "s_per_word": r.s_per_word, "group_median_s_per_word": float(med[i])}
                        for i, r in bad.iterrows()]}


def main() -> int:
    out = {"rule": f"invalid iff ms_per_eval > {FACTOR} x median(ms_per_eval) within its group", "files": []}
    for p in sorted(ATT.glob("*.jsonl")):
        if p.name.startswith(("pareto_", "batching_audit", "notinject_triggers")):
            r = audit(p)
            if r:
                out["files"].append(r)
                print(f"{r['file']}: {r['n_invalid']}/{r['n_rows']} invalid")
    dp = ATT / "downstream_pairs.jsonl"
    if dp.exists():
        r = audit_downstream(dp)
        out["files"].append(r)
        print(f"{r['file']}: {r['n_invalid']}/{r['n_rows']} invalid")
    out["notes"] = ["throw-away cost probe (not saved) hit a 14,235 s laptop-sleep outlier; never entered results/raw",
                    "downstream_pairs: the item in flight when Windows entered Modern Standby (System log Kernel-Power "
                    "506 at 2026-12-22 23:26:26, 507 at 2026-12-23 09:47:00) recorded ~37,838 s; flagged invalid by the "
                    "rule above. Its removal set / flip are deterministic and kept.",
                    "pareto_tfidf_logreg.jsonl is the quiet idle-CPU re-run (2026-12-23 12:50); flipped / "
                    "removed_indices / n_evals identical to the contended first run on 5292/5292 rows, score diff 0"]
    (ATT / "timing_validity.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
