"""Phase 7: Stage-4 per-call latency WITHOUT the 20x-median exclusion, split by tool tier (the distribution is bimodal:
read-only calls skip egress/taint; the 20x rule, designed for homogeneous attribution items, would drop the legitimately
slower high-tier calls). Reads results/raw/systems/component_latency_*.jsonl; writes stage4_latency_split.csv."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SYS = ROOT / "results" / "raw" / "systems"
d = pd.concat([pd.read_json(p, lines=True) for p in SYS.glob("component_latency_*.jsonl")])
d = d[d.component == "stage4_gate"]
# tier of each call = the tier recorded by the gate in the stored Phase-6 rows is not in this file; recompute from timing
# input: high-tier calls are the ones whose untrusted context was examined -> use n_untrusted_chars>0 OR decision != ALLOW
# is NOT a tier. Instead re-derive tiers from the registries used by the benchmark.
import sys
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))
from bench_components import stage4_gates, stage4_workload  # noqa: E402

g = stage4_gates("v2")
tier = {}
for w in stage4_workload():
    spec = g[w["cfg"]].registry.get(w["call"]["name"])
    tier[w["id"]] = spec.tier.value if spec else "unknown"
d["tier"] = d["id"].map(tier)
d["tier_group"] = np.where(d.tier == "read_only", "read_only", "external/state (egress+taint+confirm)")
rows = []
for keys, grp in [*d.groupby(["variant"]), *d.groupby(["variant", "tier_group"])]:
    keys = keys if isinstance(keys, tuple) else (keys,)
    x = grp.latency_ms.to_numpy()
    rows.append({"variant": keys[0], "group": keys[1] if len(keys) > 1 else "all calls", "n": len(x),
                 "p50_ms": np.percentile(x, 50), "p95_ms": np.percentile(x, 95), "p99_ms": np.percentile(x, 99),
                 "mean_ms": x.mean(), "max_ms": x.max(), "exclusion": "none (all timed calls)"})
out = pd.DataFrame(rows)
out.to_csv(SYS / "stage4_latency_split.csv", index=False)
print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
