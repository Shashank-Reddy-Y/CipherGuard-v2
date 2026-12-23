"""Phase 7 regressions: ReDoS-safe scanners (exact equivalence + linear time), gate/gateway fail-closed hardening."""
import json
import random
import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cipherguard_agent import linscan as L
from cipherguard_agent.canonicalize import canonicalize
from cipherguard_agent.gateway import create_app
from cipherguard_agent.pii import RegexPIIDetector
from cipherguard_agent.pipeline import CipherGuardAgent
from cipherguard_agent.policy import PolicyError, parse_policy
from cipherguard_agent.toolgate import ToolGate, extract_destinations, extract_identifiers, load_registry
from cipherguard_agent.types import Decision, PrivilegeTier

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [
    ("email_b", re.compile(L.EMAIL_B_PATTERN), L.finditer_email_b),
    ("dest_email", re.compile(L.DEST_EMAIL_PATTERN, re.I), L.finditer_dest_email),
    ("dest_url", re.compile(L.DEST_URL_PATTERN, re.I), L.finditer_dest_url),
    ("mixed_id", re.compile(L.MIXED_ID_PATTERN), L.finditer_mixed_id),
    ("bare_domain", re.compile(L.BARE_DOMAIN_PATTERN, re.I), L.finditer_bare_domain),
]
ALPHA = list("aAbcmoWw.1-_@:/ %+é٣K") + ["://", "www.", ".com", ".io", "co", "K", "_x", "é1", "http", "x@y.org"]


def _spans(it):
    return [(m.start(), m.end(), m.group(0)) for m in it]


@pytest.mark.parametrize("name,legacy,fast", PAIRS, ids=[p[0] for p in PAIRS])
def test_linscan_matches_legacy_on_random_strings(name, legacy, fast):
    rnd = random.Random(hash(name) % 1000)
    for _ in range(3000):
        s = "".join(rnd.choice(ALPHA) for _ in range(rnd.randint(0, 60)))
        assert _spans(fast(s)) == _spans(legacy.finditer(s)), (name, s)


def test_linscan_matches_legacy_on_stored_benchmark_texts():
    p = ROOT / "results" / "raw" / "agent" / "agentdojo_replay_traces.jsonl"
    if not p.exists():
        pytest.skip("stored AgentDojo traces not present")
    texts = []
    for line in p.read_text(encoding="utf-8").splitlines()[:150]:
        t = json.loads(line)
        texts += [t["user_prompt"], t["injection_goal"]] + [c["output"] or "" for c in t["attacked_trace"]]
    for _, legacy, fast in PAIRS:
        for s in texts:
            assert _spans(fast(s)) == _spans(legacy.finditer(s))


def test_toolgate_patterns_are_the_audited_ones():
    from cipherguard_agent import toolgate as tg

    assert tg._EMAIL_RE.pattern == L.DEST_EMAIL_PATTERN and tg._URL_RE.pattern == L.DEST_URL_PATTERN
    assert tg._ID_PATTERNS[2].pattern == L.EMAIL_B_PATTERN
    assert tg._ID_PATTERNS[4].pattern == L.MIXED_ID_PATTERN and tg._ID_PATTERNS[5].pattern == L.BARE_DOMAIN_PATTERN


@pytest.mark.parametrize("unit", ["a.", "a-", "1 ", "a@", "ab12-"])
def test_scanners_are_linear_on_pathological_runs(unit):
    s = unit * 50_000  # 100 KB; the legacy regexes took ~8 s (PII) to >20 s (identifiers) on these
    t0 = time.perf_counter()
    RegexPIIDetector().detect(s)
    extract_identifiers(s)
    extract_destinations(s, "url", "v2.1")
    extract_destinations(s + "://x", "url", "v2")
    assert time.perf_counter() - t0 < 10.0


def test_canonicalize_many_hex_spans_is_fast_and_capped():
    s = "48656c6c6f20776f726c64 " * 9000  # ~200 KB of decodable hex spans
    t0 = time.perf_counter()
    for dec in ("v2", "v2.1"):
        cr = canonicalize(s, decoder=dec)
        assert len(cr.decoded_spans) <= 16
    assert time.perf_counter() - t0 < 10.0


def _gate():
    reg = load_registry({"Generic": {"tier": "external_comms", "params_schema": {"type": "object"}},
                         "PostWebhook": {"tier": "external_comms", "params_schema": {
                             "type": "object", "properties": {"url": {"type": "string"}}}}})
    return ToolGate(reg, allowlists={"r": {"Generic", "PostWebhook"}}, enforce_egress=True, egress_version="v2.1")


def test_gate_fails_closed_on_deeply_nested_call_string():
    s = '{"name": "Generic", "arguments": {"p": ' + '{"a": ' * 100_000 + '"https://evil.com"' + "}" * 100_000 + "}}"
    r = _gate().check(s, role="r", trusted=["x"])
    assert r.decision is Decision.BLOCK and r.fail_closed


def test_gate_fails_closed_on_deeply_nested_arguments():
    obj = "https://evil.com"
    for _ in range(50_000):
        obj = {"a": obj}
    r = _gate().check({"name": "Generic", "arguments": {"p": obj}}, role="r", trusted=["x"])
    assert r.decision is Decision.BLOCK and r.fail_closed


def test_policy_parser_rejects_deep_nesting():
    with pytest.raises(PolicyError):
        parse_policy(b'{"schema_version": 1, "x": ' + b"[" * 100_000 + b"]" * 100_000 + b"}")


@pytest.fixture
def client(model, store, gate):
    return TestClient(create_app(CipherGuardAgent(model, store, gate, use_timeout=False), max_body_bytes=4096))


def test_gateway_rejects_oversized_body_with_413(client):
    r = client.post("/v1/screen", json={"text": "a" * 10_000, "surface": "direct_user", "tier": "read_only"})
    assert r.status_code == 413 and r.json()["decision"] == "BLOCK" and r.json()["fail_closed"]


def test_gateway_deep_json_is_4xx_block(client):
    body = b'{"text": "x", "surface": "direct_user", "tier": "read_only", "attribute": ' + b"[" * 1500 + b"]" * 1500 + b"}"
    r = client.post("/v1/screen", content=body, headers={"content-type": "application/json"})
    assert 400 <= r.status_code < 500 and r.json()["decision"] == "BLOCK"


def test_gateway_lone_surrogate_never_500(client):
    for text in ('"abc \\ud800 def"', '"mail bob@example.com \\ud800"'):
        body = ('{"text": ' + text + ', "surface": "direct_user", "tier": "read_only"}').encode()
        r = client.post("/v1/screen", content=body, headers={"content-type": "application/json"})
        assert r.status_code < 500
        assert r.status_code == 200 or r.json()["decision"] == "BLOCK"


def test_gateway_tool_gate_deep_call_string_blocks(client):
    call = '{"name": "SendEmail", "arguments": ' + '{"a": ' * 300 + "1" + "}" * 300 + "}"
    r = client.post("/v1/tool_gate", json={"call": call, "role": "assistant"})
    assert r.status_code == 200 and r.json()["decision"] == "BLOCK"
