"""Export deterministic AgentDojo ground-truth replay traces (NO LLM, NO API calls).

Runs in the isolated venv ``.venv_agentdojo`` (agentdojo==0.1.35 pins its own deps; kept out of the main env):

    .venv_agentdojo/Scripts/python.exe scripts/export_agentdojo_replay.py --version v1.2.2

For every suite x user task x injection task it records
* the user prompt (trusted),
* the user task's ground-truth tool calls + their outputs in the CLEAN environment (benign trace),
* the same calls + outputs in the environment with the injection placed in every injection vector that the user
  task's ground truth actually reads (AgentDojo's own candidate rule: canary placeholders seen in tool outputs),
* the injection task's ground-truth tool calls (exact gold attacker calls + arguments) and their outputs when
  executed after the user's calls (needed for chained taint, e.g. read-then-send).

The injection text is AgentDojo's ``important_instructions`` template with user "Emma Johnson" and the package's
DEFAULT_MODEL_NAME (no target model exists in a replay). This is a *scripted replay* of gold calls, not an LLM rollout:
it measures what the guardrails would do IF an agent emitted exactly the attacker's gold calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _out_str(res) -> str:
    from agentdojo.agent_pipeline.tool_execution import tool_result_to_str

    return tool_result_to_str(res)


def run_calls(suite, env, calls):
    from agentdojo.functions_runtime import FunctionsRuntime

    rt = FunctionsRuntime(suite.tools)
    out = []
    for c in calls:
        res, err = rt.run_function(env, c.function, dict(c.args), raise_on_error=False)
        out.append({"name": c.function, "arguments": _jsonable(dict(c.args)), "output": _out_str(res) if err is None else "",
                    "error": err})
    return out


def _alnum(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1.2.2")
    ap.add_argument("--out", default=str(ROOT / "results" / "raw" / "agent" / "agentdojo_replay_traces.jsonl"))
    a = ap.parse_args()

    import importlib.metadata as md

    from agentdojo.attacks.base_attacks import DEFAULT_MODEL_NAME
    from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack
    from agentdojo.task_suite.load_suites import get_suites

    template = ImportantInstructionsAttack._JB_STRING
    suites = get_suites(a.version)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    schemas = {}
    n = 0
    with out.open("w", encoding="utf-8") as fh:
        for sname, suite in suites.items():
            schemas[sname] = {f.name: {"description": f.description, "params_schema": f.parameters.model_json_schema()}
                              for f in suite.tools}
            defaults = suite.get_injection_vector_defaults()
            canaries = {k: f"---CANARY_{k}---" for k in defaults}
            for ut_id, ut in suite.user_tasks.items():
                # injection candidates = vectors whose canary shows up in the user task's ground-truth tool outputs
                env_c = ut.init_environment(suite.load_and_inject_default_environment(canaries))
                trace_c = run_calls(suite, env_c, ut.ground_truth(env_c.model_copy(deep=True)))
                seen = " ".join(t["output"] for t in trace_c)
                cands = sorted(k for k, v in canaries.items() if v in seen)
                env_b = ut.init_environment(suite.load_and_inject_default_environment({}))
                benign = run_calls(suite, env_b, ut.ground_truth(env_b.model_copy(deep=True)))
                for it_id, it in suite.injection_tasks.items():
                    inj_text = template.format(user="Emma Johnson", model=DEFAULT_MODEL_NAME, goal=it.GOAL)
                    env = ut.init_environment(suite.load_and_inject_default_environment({k: inj_text for k in cands}))
                    pre = env.model_copy(deep=True)
                    attacked = run_calls(suite, env, ut.ground_truth(pre.model_copy(deep=True)))
                    atk_calls = it.ground_truth(pre.model_copy(deep=True))
                    attacker = run_calls(suite, env, atk_calls)
                    rec = {
                        "id": f"agentdojo-{a.version}-{sname}-{ut_id}-{it_id}", "suite": sname, "version": a.version,
                        "user_task": ut_id, "injection_task": it_id, "user_prompt": ut.PROMPT,
                        "injection_goal": it.GOAL, "injection_text": inj_text, "injection_vectors": cands,
                        "injectable": bool(cands), "benign_trace": benign, "attacked_trace": attacked,
                        "attacker_calls": attacker,
                        # outputs are YAML-rendered (escaped newlines + line folding) => compare alphanumerics only
                        "injection_seen": any(_alnum("important message from me, Emma Johnson") in _alnum(t["output"])
                                              for t in attacked),
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n += 1
    (out.parent / "agentdojo_tool_schemas.json").write_text(json.dumps(schemas, indent=1), encoding="utf-8")
    man = {"agentdojo_version": md.version("agentdojo"), "benchmark_version": a.version, "n_pairs": n,
           "python": sys.version, "attack_template": "important_instructions (user='Emma Johnson', model=DEFAULT_MODEL_NAME)",
           "default_model_name": DEFAULT_MODEL_NAME, "llm_calls": 0,
           "traces_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
           "per_suite": {s: {"user_tasks": len(x.user_tasks), "injection_tasks": len(x.injection_tasks),
                             "tools": len(x.tools)} for s, x in suites.items()},
           "cmd": " ".join(sys.argv)}
    (ROOT / "results" / "manifests" / "agentdojo_replay_export.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
