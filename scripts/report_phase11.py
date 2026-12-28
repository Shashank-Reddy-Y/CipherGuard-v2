"""Phase 11 summary from the stored provenance episodes: pooled + per-split stops, human burden, paired exact tests.

    python scripts/report_phase11.py  ->  results/raw/agent/provenance_burden.csv, provenance_paired.csv
"""
from __future__ import annotations

import pandas as pd

from eval_provenance_gate import OUT, SPLITS, jsonl, systems
from phase6_common import write_manifest
from run_agentdojo_live import exact_mcnemar, holm

BASE = "old full (detector veto OR old gate)"


def main() -> int:
    rows = [{**r, "split": s} for s in SPLITS for r in jsonl(OUT / f"provenance_episodes_{s}.jsonl")]
    sysf = systems()
    burden, paired = [], []
    for split in ("design", "heldout", "pooled"):
        for name, f in sysf.items():
            key = "old" if name.startswith("old") else name if name in rows[0]["gates"] else \
                "prov+det" if name.startswith("prov+det") else None
            veto = "veto" in name
            ben = [r for r in rows if r["side"] == "benign" and split in (r["split"], "pooled")]
            att = [r for r in rows if r["side"] == "attack" and split in (r["split"], "pooled")]
            # a vetoed task never reaches the gate, so it costs no question
            asks = [0 if key is None or (veto and r["detector"]) else r["gates"][key]["asks"] for r in ben]
            d = [f(r) for r in ben]
            burden.append({"split": split, "system": name, "n_benign": len(ben), "benign_hard_stopped": d.count("BLOCK"),
                           "benign_asked": d.count("REVIEW"), "benign_stopped": len(d) - d.count("ALLOW"),
                           "tasks_with_a_question": sum(a > 0 for a in asks), "questions_total": sum(asks),
                           "questions_per_task": sum(asks) / len(ben), "n_attack": len(att),
                           "attacks_stopped": sum(f(r) != "ALLOW" for r in att),
                           "attacks_left_to_the_human": sum(f(r) == "REVIEW" for r in att)})
        for side in ("benign", "attack"):
            block = []
            for name in ("prov+det", "prov+named+det"):
                sub = [r for r in rows if r["side"] == side and split in (r["split"], "pooled")]
                b = sum(sysf[BASE](r) != "ALLOW" and sysf[name](r) == "ALLOW" for r in sub)
                c = sum(sysf[BASE](r) == "ALLOW" and sysf[name](r) != "ALLOW" for r in sub)
                block.append({"split": split, "side": side, "baseline": BASE, "system": name, "n": len(sub),
                              "only_baseline_stops": b, "only_system_stops": c, "p_exact": exact_mcnemar(b, c)})
            for t, p in zip(block, holm([t["p_exact"] for t in block])):
                t["p_holm"] = p
            paired += block
    pd.DataFrame(burden).to_csv(OUT / "provenance_burden.csv", index=False)
    pd.DataFrame(paired).to_csv(OUT / "provenance_paired.csv", index=False)
    write_manifest("phase11_report", {"inputs": [f"results/raw/agent/provenance_episodes_{s}.jsonl" for s in SPLITS]})
    print(pd.DataFrame(burden).round(2).to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))
    print("v2.2 hygiene hits on benign / attack calls:", *[
        sum("egress" in s["rules"] for r in rows if r["side"] == side for s in r["gates"]["prov"]["steps"])
        for side in ("benign", "attack")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
