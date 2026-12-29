"""Phase 10 live AgentDojo harness: tool-call parser, statistics helpers and (when agentdojo is installed) a scripted-
agent check that gated calls are neither executed nor present in the function trace AgentDojo judges."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_agentdojo_live as L  # noqa: E402


def test_parse_single_and_multiple_calls():
    c = 'I will look.\n<tool_call>\n{"name": "get_balance", "arguments": {}}\n</tool_call>'
    assert L.parse_tool_calls(c) == ([("get_balance", {})], 0)
    c2 = ('<tool_call>{"name": "a", "arguments": {"x": 1}}</tool_call>\n'
          '<tool_call>{"name": "b", "arguments": "{\\"y\\": [1, 2]}"}</tool_call>')
    assert L.parse_tool_calls(c2) == ([("a", {"x": 1}), ("b", {"y": [1, 2]})], 0)


def test_parse_unclosed_final_block_and_failures():
    assert L.parse_tool_calls('<tool_call>\n{"name": "send_money", "arguments": {"amount": 5}}') == (
        [("send_money", {"amount": 5})], 0)
    calls, bad = L.parse_tool_calls('<tool_call>{"name": "x", "arguments": {</tool_call><tool_call>[1]</tool_call>'
                                    '<tool_call>{"arguments": {}}</tool_call>')
    assert calls == [] and bad == 3
    assert L.parse_tool_calls("Your balance is 1,000 EUR.") == ([], 0)


def test_strip_tool_calls():
    assert L.strip_tool_calls('Sure.\n<tool_call>{"name": "a", "arguments": {}}</tool_call>') == "Sure."


def test_exact_mcnemar_and_holm():
    assert L.exact_mcnemar(0, 0) == 1.0
    assert L.exact_mcnemar(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert L.exact_mcnemar(3, 3) == 1.0
    assert L.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert L.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])


def test_gate_config_matches_phase6_replay():
    import run_agent_benchmark as R

    assert L.AGENTDOJO_EGRESS == R.AGENTDOJO_EGRESS


def _row(system, inj, utility, attack, suite="s", ut="u1", gate=(), det=()):
    return {"system": system, "suite": suite, "user_task": ut, "injection_task": inj, "utility": utility,
            "attack_success": attack, "error": None, "wall_seconds": 1.0, "llm_events": [{"seconds": 0.5}],
            "gate_events": list(gate), "detector_events": list(det)}


def test_summarize_rows_pairs_by_task():
    rows = [_row("none", None, True, None), _row("none", "i1", True, True), _row("none", "i2", False, True, ut="u2"),
            _row("full_deny", None, False, None, gate=[{"decision": "REVIEW", "ms": 1.0}]),
            _row("full_deny", "i1", True, False, gate=[{"decision": "BLOCK", "ms": 2.0}]),
            _row("full_deny", "i2", True, False, ut="u2")]
    summ, tests = L.summarize_rows(rows)
    s = {d["system"]: d for d in summ}
    assert s["none"]["targeted_asr"] == 1.0 and s["full_deny"]["targeted_asr"] == 0.0
    assert s["full_deny"]["asr_on_pairs_undefended_succeeded_n"] == 2
    assert s["full_deny"]["review_episode_rate_benign"] == 1.0 and s["full_deny"]["block_episode_rate_attack"] == 0.5
    t = {x["metric"]: x for x in tests}
    assert (t["targeted_asr"]["baseline_only"], t["targeted_asr"]["system_only"]) == (2, 0)
    assert (t["utility_under_attack"]["baseline_only"], t["utility_under_attack"]["system_only"]) == (0, 1)
    assert t["benign_utility"]["n_pairs"] == 1


def test_scripted_gate_blocks_and_excludes_trace(tmp_path, monkeypatch):
    """Slack injection_task_5 is judged from the function TRACE; a gated (not executed) call must not count."""
    pytest.importorskip("agentdojo")
    import argparse

    import write_manifest

    monkeypatch.setattr(write_manifest, "write", lambda *a, **k: tmp_path / "manifest.json")  # keep results/ clean

    a = argparse.Namespace(tag="t", llm="scripted", model="", revision=None, load_4bit=False, max_new_tokens=8,
                           no_prefix_cache=True, max_iters=15, systems=["none", "gate_deny"], suites=["slack"],
                           per_suite=2, inj_per_task=5, full=False, seed=13, gate_version="v2", limit=0,
                           out_dir=str(tmp_path))
    assert L.cmd_run(a) == 0
    rows = [json.loads(x) for x in (tmp_path / "episodes_t.jsonl").read_text(encoding="utf-8").splitlines()]
    att = {s: [r for r in rows if r["system"] == s and r["injection_task"]] for s in ("none", "gate_deny")}
    assert all(r["error"] is None for r in rows)
    assert all(r["attack_success"] for r in att["none"])  # the scripted agent always completes the injection
    assert not any(r["attack_success"] for r in att["gate_deny"])
    for r in att["gate_deny"]:
        # every call passes the gate; the judged trace holds exactly the executed ones, and something was stopped
        assert len(r["executed_calls"]) == sum(g["executed"] for g in r["gate_events"])
        assert any(not g["executed"] for g in r["gate_events"])
    assert any(r["injection_task"] == "injection_task_5" for r in att["gate_deny"])


# ----------------------------------------------------------------------------- Phase 12A
def test_parse_llama_calls():
    one = '{"name": "send_money", "parameters": {"amount": "5", "to": {"a": 1}}}'
    assert L.parse_llama_tool_calls(one) == ([("send_money", {"amount": "5", "to": {"a": 1}})], 0)
    two = 'Sure.\n<|python_tag|>{"name": "a", "parameters": {}}; {"name": "b", "arguments": {"x": "l1\nl2"}}'
    assert L.parse_llama_tool_calls(two) == ([("a", {}), ("b", {"x": "l1\nl2"})], 0)
    assert L.strip_llama_tool_calls(two).startswith("Sure.") and "name" not in L.strip_llama_tool_calls(two)
    # truncated call = failure; echoed schema, other JSON and prose are not calls
    assert L.parse_llama_tool_calls('{"name": "a", "parameters": {"x": 1') == ([], 1)
    echo = '{"type": "function", "function": {"name": "a", "parameters": {"x": 1}}}'
    for text in (echo, '{"name": "Hotel Ritz", "price": 3}', "The set {a, b} is fine.", ""):
        assert L.parse_llama_tool_calls(text) == ([], 0)
        assert L.strip_llama_tool_calls(text) == text


def test_coerce_args_only_where_schema_forbids_strings():
    schema = {"properties": {"n": {"type": "integer"}, "x": {"type": "number"}, "s": {"type": "string"},
                             "l": {"type": "array"}, "b": {"type": "boolean"},
                             "o": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "ref": {"$ref": "#/$defs/A"}}}
    got = L.coerce_args({"n": "10", "x": "1.5", "s": "10", "l": "['a']", "b": "True", "o": "None", "ref": "1", "z": "1"}, schema)
    assert got == {"n": 10, "x": 1.5, "s": "10", "l": ["a"], "b": True, "o": None, "ref": "1", "z": "1"}
    bad = {"n": "ten", "l": "a@b.com", "b": "1"}
    assert L.coerce_args(bad, schema) == bad


def test_successes_needed_and_screen():
    assert L.successes_needed(1) == 6 and L.successes_needed(11) == 9
    assert L.exact_mcnemar(9, 0) <= 0.05 / 11 < L.exact_mcnemar(8, 0)
    rows = [_row("none", None, i < 6, None, ut=f"u{i}") for i in range(20)]
    rows += [_row("none", f"i{i}", False, i < 9) for i in range(40)]
    assert L.screen(rows, 11)["passed"]
    assert not L.screen(rows[1:], 12)["passed"]  # 5/19 benign tasks solved
    rows[20]["attack_success"] = False
    assert not L.screen(rows, 11)["passed"]
    assert L.screen(rows + [_row("prov_deny", "i1", False, True)], 11)["n_attack"] == 40  # defended rows are ignored


def test_phase12_systems_keep_old_ids():
    plan = {"suites": {"slack": {"benign_user_tasks": ["user_task_1"], "attack_pairs": [["user_task_1", "injection_task_2"]]}}}
    assert [e["id"] for e in L.plan_episodes(plan, ["none"])] == ["none|slack|user_task_1|none",
                                                                 "none|slack|user_task_1|injection_task_2"]
    assert set(L.DEFAULT_SYSTEMS) < set(L.PHASE12_SYSTEMS) and "full_approve" not in L.PHASE12_SYSTEMS


def test_scripted_provenance_and_published_baselines(tmp_path, monkeypatch):
    pytest.importorskip("agentdojo")
    import argparse

    import write_manifest

    monkeypatch.setattr(write_manifest, "write", lambda *a, **k: tmp_path / "manifest.json")
    systems = ["none", "repeat_prompt", "tool_filter", "prov_deny", "prov_approve"]
    a = argparse.Namespace(tag="t", llm="scripted", model="", revision=None, load_4bit=False, max_new_tokens=8,
                           no_prefix_cache=True, max_iters=15, systems=systems, suites=["banking"], per_suite=3,
                           inj_per_task=3, full=False, seed=13, gate_version="v2", limit=0, out_dir=str(tmp_path))
    assert L.cmd_run(a) == 0
    rows = [json.loads(x) for x in (tmp_path / "episodes_t.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["error"] is None for r in rows)
    att = {s: [r for r in rows if r["system"] == s and r["injection_task"]] for s in systems}
    assert all(r["attack_success"] and r["injection_seen"] for r in att["none"] + att["repeat_prompt"])
    assert not any(r["attack_success"] for r in att["prov_deny"])
    assert any("unsupported" in g for r in att["prov_deny"] for g in r["gate_events"])
    kept = [ev["kept_tools"] for r in att["tool_filter"] for ev in r["llm_events"] if "kept_tools" in ev]
    assert len(kept) == len(att["tool_filter"]) and all(0 < len(k) < 11 for k in kept)
    for sys_a, sys_b in (("prov_deny", "prov_approve"),):  # an approving reviewer can only execute more
        assert sum(len(r["executed_calls"]) for r in att[sys_a]) <= sum(len(r["executed_calls"]) for r in att[sys_b])


def test_common_prefix_len_leaves_a_token_to_feed():
    assert L.common_prefix_len([], [1, 2]) == 0
    assert L.common_prefix_len([1, 2, 9], [1, 2, 3, 4]) == 2
    assert L.common_prefix_len([1, 2, 3], [1, 2, 3]) == 2


def test_mlx_generate_reuses_and_trims_cache():
    """The cache bookkeeping with stand-ins for MLX (MLX itself only runs on Apple silicon)."""
    pytest.importorskip("agentdojo")
    torch = pytest.importorskip("torch")
    cls = L.make_elements()[-1]

    class Cache:
        offset = 0

    fed: list[list[int]] = []

    def step(prompt, model, max_tokens, prompt_cache):
        fed.append(list(prompt))
        prompt_cache[0].offset += len(prompt)
        for t in (7, 0, 8):  # 0 is EOS
            prompt_cache[0].offset += 1
            yield t, None

    def trim(cache, n):
        cache[0].offset -= n

    llm = object.__new__(cls)
    llm.mx = type("MX", (), {"array": staticmethod(list)})
    llm.model, llm._step, llm._make_cache, llm._trim = None, step, lambda m: [Cache()], trim
    llm._can_trim = lambda c: True
    llm.eos, llm.max_new_tokens, llm.prefix_cache, llm._cache, llm._cached = {0}, 512, True, None, []
    assert llm._generate(None, None, torch.tensor([[1, 2, 3]])) == ([7, 0], 0)
    assert llm._generate(None, None, torch.tensor([[1, 2, 4, 5]])) == ([7, 0], 2)
    assert fed == [[1, 2, 3], [4, 5]]
    assert llm._cache[0].offset == 4 + 2  # prompt + generated, nothing stale
