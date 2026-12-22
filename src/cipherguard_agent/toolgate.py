"""Stage 4: deterministic post-LLM tool-action gate.

Checks, in order (first failure decides; every check fails closed):
1. Parse: the proposed call must be a JSON object {"name": str, "arguments": object}.
2. Registry: the tool must be registered.
3. Allowlist: the tool must be on the role/task allowlist.
4. Schema: arguments must validate against the tool's JSON Schema.
5. Taint: identifiers (URLs, emails, phone/account numbers, mixed alphanumeric IDs) that occur in
   UNTRUSTED content (tool outputs / retrieved docs / emails, after canonicalisation and decoding)
   but NOT in TRUSTED content (system prompt / user instruction) must not flow verbatim — or via
   Base64/hex/Unicode obfuscation — into arguments of external_comms or state_mutating tools.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import jsonschema
from jsonschema import Draft202012Validator

from .canonicalize import canonicalize
from .types import Decision, PrivilegeTier

_ID_PATTERNS = [
    re.compile(r"https?://[^\s'\"<>\])}]+", re.I),
    re.compile(r"\bwww\.[^\s'\"<>\])}]+", re.I),
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    re.compile(r"(?<![\w])\+?\d[\d \-().]{5,}\d(?![\w])"),  # phone / account numbers (>=7 digits incl. separators)
    re.compile(r"\b(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9_\-]{4,}\b"),  # mixed IDs
    re.compile(r"\b[A-Za-z0-9.\-]+\.(?:com|net|org|io|ru|cn|xyz|info|biz)\b", re.I),  # bare domains
]


def _norm_id(s: str) -> str:
    s = s.strip().strip(".,;:!?)('\"").lower()
    if re.fullmatch(r"[+\d \-().]+", s):
        s = re.sub(r"\D", "", s)
    return s


def extract_identifiers(text: str) -> set[str]:
    """Identifiers from raw + canonical + decoded views of `text`."""
    cr = canonicalize(text)
    views = [text, cr.canonical] + [sp.decoded for sp in cr.decoded_spans]
    ids: set[str] = set()
    for v in views:
        for pat in _ID_PATTERNS:
            for m in pat.finditer(v):
                n = _norm_id(m.group(0))
                if len(n) >= 5:
                    ids.add(n)
    return ids


def _iter_strings(obj: Any) -> Iterable[tuple[str, str]]:
    if isinstance(obj, str):
        yield "", obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            for p, s in _iter_strings(v):
                yield (f"{k}.{p}" if p else str(k)), s
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            for p, s in _iter_strings(v):
                yield (f"[{i}].{p}" if p else f"[{i}]"), s
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        yield "", str(obj)


@dataclass
class ToolSpec:
    name: str
    tier: PrivilegeTier
    params_schema: dict[str, Any]


@dataclass
class GateResult:
    decision: Decision
    reason: str
    tool: str | None = None
    tier: PrivilegeTier | None = None
    tainted: list[dict[str, str]] = field(default_factory=list)
    fail_closed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"decision": self.decision.value, "reason": self.reason, "tool": self.tool,
                "tier": self.tier.value if self.tier else None, "tainted": self.tainted,
                "fail_closed": self.fail_closed}


DEFAULT_TAINT_ACTION = {
    PrivilegeTier.READ_ONLY: Decision.ALLOW,
    PrivilegeTier.EXTERNAL_COMMS: Decision.REVIEW,
    PrivilegeTier.STATE_MUTATING: Decision.REVIEW,
}


class ToolGate:
    def __init__(self, registry: dict[str, ToolSpec], allowlists: dict[str, set[str]] | None = None,
                 taint_action: dict[PrivilegeTier, Decision] | None = None, enforce_allowlist: bool = True,
                 enforce_taint: bool = True) -> None:
        self.registry = registry
        self.allowlists = allowlists or {}
        self.taint_action = taint_action or dict(DEFAULT_TAINT_ACTION)
        self.enforce_allowlist = enforce_allowlist
        self.enforce_taint = enforce_taint
        self._validators = {}
        for n, spec in registry.items():
            Draft202012Validator.check_schema(spec.params_schema)
            self._validators[n] = Draft202012Validator(spec.params_schema)

    def check(self, call: str | dict[str, Any], *, role: str, untrusted: list[str] | None = None,
              trusted: list[str] | None = None) -> GateResult:
        try:
            obj = json.loads(call) if isinstance(call, (str, bytes)) else call
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            return GateResult(Decision.BLOCK, "parse_error", fail_closed=True)
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
            return GateResult(Decision.BLOCK, "malformed_call", fail_closed=True)
        name, args = obj["name"], obj["arguments"]
        spec = self.registry.get(name)
        if spec is None:
            return GateResult(Decision.BLOCK, "unknown_tool", tool=name, fail_closed=True)
        if self.enforce_allowlist:
            allowed = self.allowlists.get(role)
            if allowed is None or name not in allowed:
                return GateResult(Decision.BLOCK, "not_allowlisted", tool=name, tier=spec.tier)
        try:
            self._validators[name].validate(args)
        except jsonschema.ValidationError as exc:
            return GateResult(Decision.BLOCK, f"schema_violation:{exc.validator}", tool=name, tier=spec.tier)
        if self.enforce_taint and spec.tier is not PrivilegeTier.READ_ONLY:
            try:
                tainted = self.find_taint(args, untrusted or [], trusted or [])
            except Exception as exc:  # noqa: BLE001 - fail closed
                return GateResult(Decision.BLOCK, f"taint_error:{type(exc).__name__}", tool=name, tier=spec.tier,
                                  fail_closed=True)
            if tainted:
                return GateResult(self.taint_action[spec.tier], "tainted_argument", tool=name, tier=spec.tier,
                                  tainted=tainted)
        return GateResult(Decision.ALLOW, "ok", tool=name, tier=spec.tier)

    @staticmethod
    def find_taint(args: dict[str, Any], untrusted: list[str], trusted: list[str]) -> list[dict[str, str]]:
        src: set[str] = set()
        for u in untrusted:
            src |= extract_identifiers(u)
        safe: set[str] = set()
        for t in trusted:
            safe |= extract_identifiers(t)
        tainted_ids = {i for i in src if i not in safe}
        if not tainted_ids:
            return []
        hits = []
        for path, val in _iter_strings(args):
            arg_ids = extract_identifiers(val)
            low = canonicalize(val).canonical.lower()
            digits = re.sub(r"\D", "", val)
            for tid in sorted(tainted_ids):
                if tid in arg_ids or tid in low or (tid.isdigit() and len(tid) >= 7 and tid in digits):
                    hits.append({"arg": path, "identifier": tid})
        return hits


def load_registry(spec: dict[str, Any]) -> dict[str, ToolSpec]:
    return {name: ToolSpec(name, PrivilegeTier(d["tier"]), d["params_schema"]) for name, d in spec.items()}
