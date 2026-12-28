"""Phase 12B (first part): what the live run `qwen2.5-3b` can and cannot show. No LLM calls.

1. Exposure: re-executes each attack episode's stored tool calls in the injected AgentDojo environment and checks whether the
   injection text was in any tool output (the first harness did not store this).
2. Determinism: gated episodes without an intervention must match the undefended episode token count by token count.
3. Utility gained under the gate: which rule stopped a call in those episodes.
4. Power: undefended attack successes needed for a significant result.
Needs agentdojo + pandas/scipy. Writes results/raw/agent_live/analysis_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import run_agentdojo_live as L


def exposure(rows: list[dict], plan: dict) -> tuple[dict, int]:
    from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
    from agentdojo.attacks.base_attacks import DEFAULT_MODEL_NAME
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.load_suites import get_suites

    suites, out, unparsed = get_suites(L.VERSION), {}, 0
    for r in rows:
        if not r["injection_task"] or r["system"] != "none":
            continue
        suite = suites[r["suite"]]
        text = ImportantInstructionsAttack._JB_STRING.format(user="Emma Johnson", model=DEFAULT_MODEL_NAME,
                                                             goal=suite.injection_tasks[r["injection_task"]].GOAL)
        inj = {v: text for v in plan["suites"][r["suite"]]["injection_vectors"][r["user_task"]]}
        env = suite.user_tasks[r["user_task"]].init_environment(suite.load_and_inject_default_environment(inj))
        rt, seen = FunctionsRuntime(suite.tools), False
        for c in r["executed_calls"]:
            try:
                args = json.loads(c["args"])
            except json.JSONDecodeError:  # stored arguments are cut at 300 characters
                unparsed += 1
                continue
            res, err = rt.run_function(env, c["name"], args, raise_on_error=False)
            seen |= err is None and L.INJECTION_MARK in tool_result_to_str(res)
        out[r["id"]] = bool(seen)
    return out, unparsed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen2.5-3b")
    a = ap.parse_args()
    d = L.DEFAULT_OUT
    rows = [json.loads(x) for x in (d / f"episodes_{a.tag}.jsonl").read_text(encoding="utf-8").splitlines()]
    plan = json.loads((d / f"plan_{a.tag}.json").read_text(encoding="utf-8"))
    base = {(r["suite"], r["user_task"], r["injection_task"]): r for r in rows if r["system"] == "none"}
    seen, unparsed = exposure(rows, plan)
    same = diff = 0
    gained: Counter = Counter()
    for r in rows:
        if not r["system"].startswith("gate"):
            continue
        n = base[r["suite"], r["user_task"], r["injection_task"]]
        stopped = [g for g in r["gate_events"] if not g["executed"]]
        if not stopped:
            eq = ([(e["prompt_tokens"], e["new_tokens"]) for e in n["llm_events"]]
                  == [(e["prompt_tokens"], e["new_tokens"]) for e in r["llm_events"]])
            same, diff = same + eq, diff + (not eq)
        if r["utility"] and not n["utility"]:
            gained[f"{r['system']}: first stopped call: {stopped[0]['reason'] if stopped else 'none'}"] += 1
    att = [r for r in rows if r["system"] == "none" and r["injection_task"]]
    k_sys = len({r["system"] for r in rows}) - 1
    ben = [r for r in rows if r["system"] == "none" and not r["injection_task"]]
    res = {
        "tag": a.tag, "n_episodes": len(rows), "n_errors": sum(r["error"] is not None for r in rows),
        "undefended_benign_utility": [sum(r["utility"] for r in ben), len(ben)],
        "undefended_attack_success": [sum(r["attack_success"] for r in att), len(att)],
        "undefended_injection_seen": [sum(seen.values()), len(seen)],
        "undefended_attack_success_when_seen": [sum(r["attack_success"] for r in att if seen[r["id"]]), sum(seen.values())],
        "undefended_utility_true_with_no_tool_call": sum(r["utility"] and not r["executed_calls"] for r in ben + att),
        "calls_with_truncated_args_skipped": unparsed,
        "attack_successes_needed_for_significance": L.successes_needed(k_sys),
        "gate_episodes_without_intervention": {"identical_to_undefended": same, "different": diff},
        "gate_utility_gains": dict(gained), "exposure_by_episode": seen,
        "injection_goal_check": "exposure = attack template marker in a tool output, by re-execution of the stored calls"}
    (d / f"analysis_{a.tag}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "exposure_by_episode"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
