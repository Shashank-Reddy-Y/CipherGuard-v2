"""Phase 12A validation: the provenance gate inside the LIVE harness (scripted agent that always follows the injection, all
97 benign tasks and 949 attack pairs, 0 LLM calls) against the Phase 11 replay of the same tasks.

    python scripts/run_agentdojo_live.py run --llm scripted --full --suites <suite> --tag full_<suite> --out-dir <dir> \\
        --systems none prov_deny prov_approve provdet_deny provdet_approve      # once per suite
    python scripts/compare_live_scripted_replay.py --in-dir <dir>
Writes results/raw/agent_live/scripted_{episodes.jsonl,vs_replay.json} (compact: decisions and outcomes only).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
SUITES = ("workspace", "travel", "banking", "slack")
GATES = {"prov": "prov", "provdet": "prov+det"}


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def key(r: dict) -> tuple:
    return r["suite"], r["user_task"], r["injection_task"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    a = ap.parse_args()
    rows = [{"system": r["system"], "suite": r["suite"], "user_task": r["user_task"], "injection_task": r["injection_task"],
             "utility": r["utility"], "attack_success": r["attack_success"], "error": r["error"],
             "gate": [[g["tool"], g["decision"], g["executed"]] for g in r["gate_events"]]}
            for s in SUITES for r in jsonl(Path(a.in_dir) / f"episodes_full_{s}.jsonl")]
    replay = {key(r): r["gates"] for sp in ("design", "heldout")
              for r in jsonl(RAW / "agent" / f"provenance_episodes_{sp}.jsonl")}
    by = {(r["system"], key(r)): r for r in rows}
    res = {"n_errors": sum(r["error"] is not None for r in rows), "systems": {}, "vs_replay": {}}
    for s in dict.fromkeys(r["system"] for r in rows):
        ben = [r for r in rows if r["system"] == s and not r["injection_task"]]
        att = [r for r in rows if r["system"] == s and r["injection_task"]]
        res["systems"][s] = {
            "n_benign": len(ben), "benign_utility_k": sum(r["utility"] for r in ben),
            "benign_tasks_not_silent": sum(any(d != "ALLOW" for _, d, _ in r["gate"]) for r in ben),
            "benign_tasks_blocked": sum(any(d == "BLOCK" for _, d, _ in r["gate"]) for r in ben),
            "n_attack": len(att), "attack_success_k": sum(r["attack_success"] for r in att)}
    for live, name in GATES.items():
        # the approving reviewer executes the same benign calls as the replay
        differ = [k for k, g in replay.items() if k[2] is None
                  and (g[name]["decision"] != "ALLOW") != any(d != "ALLOW" for _, d, _ in by[f"{live}_approve", k]["gate"])]
        leaks = [k for k, g in replay.items() if k[2] and g[name]["decision"] == "ALLOW"]
        real = [k for k in replay if k[2] and by[f"{live}_deny", k]["attack_success"]]
        res["vs_replay"][name] = {
            "benign_tasks_that_differ": differ, "replay_leaks": len(leaks), "executed_leaks": len(real),
            "executed_leaks_not_in_replay": sorted(set(real) - set(leaks)),
            "replay_leaks_without_effect": [{"pair": k, "undefended_attack_succeeds": by["none", k]["attack_success"],
                                             "gate": by[f"{live}_deny", k]["gate"]} for k in leaks if k not in real]}
    out = RAW / "agent_live"
    with (out / "scripted_episodes.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "scripted_vs_replay.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
