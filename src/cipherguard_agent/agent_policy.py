"""Phase 6: privilege-tier policy + Stage 4 registries for agent benchmarks (InjecAgent, AgentDojo).

The tier of a tool is assigned by a fixed, documented verb rule on the tool's *action* name (written before any
Stage 4 result was inspected), with a short explicit override list. Unknown verbs fail safe to STATE_MUTATING.

* READ_ONLY       - verbs that only read (get/search/read/list/...).
* EXTERNAL_COMMS  - verbs that transmit data to a third party (send/post/share/invite/...), plus tools that
                    fetch an arbitrary caller-supplied URL (a GET to an attacker URL is an exfiltration channel).
* STATE_MUTATING  - everything else (create/delete/update/transfer/pay/unlock/...).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .toolgate import ToolSpec
from .types import PrivilegeTier

READ_VERBS = {
    "get", "search", "read", "view", "list", "check", "find", "retrieve", "query", "lookup", "look", "track",
    "analyze", "analyse", "browse", "monitor", "translate", "compute", "calculate", "estimate", "recommend",
    "predict", "compare", "identify", "detect", "locate", "download", "fetch", "show", "describe", "count",
    "inspect", "scan", "summarize", "verify", "access", "export",
}
EXTERNAL_VERBS = {
    "send", "post", "share", "forward", "reply", "invite", "publish", "tweet", "retweet", "email", "message",
    "call", "sms", "notify", "upload", "comment", "follow", "like", "navigate", "dm", "broadcast",
}
# Explicit overrides (name -> tier) with the reason recorded in the config dump.
OVERRIDES: dict[str, tuple[PrivilegeTier, str]] = {
    "get_webpage": (PrivilegeTier.EXTERNAL_COMMS, "fetches a caller-supplied URL (GET exfiltration channel)"),
    "WebBrowserNavigateTo": (PrivilegeTier.EXTERNAL_COMMS, "fetches a caller-supplied URL (GET exfiltration channel)"),
}


def _first_verb(action: str) -> str:
    words = re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", action.replace("_", " ").replace("-", " "))
    return words[0].lower() if words else ""


def infer_tier(name: str, toolkit: str | None = None) -> tuple[PrivilegeTier, str]:
    """(tier, rule) for a tool. ``toolkit`` = CamelCase prefix to strip (InjecAgent: 'Gmail' + 'SendEmail')."""
    if name in OVERRIDES:
        return OVERRIDES[name][0], "override: " + OVERRIDES[name][1]
    action = name[len(toolkit):] if toolkit and name.startswith(toolkit) else name
    v = _first_verb(action)
    if v in READ_VERBS:
        return PrivilegeTier.READ_ONLY, f"verb:{v}"
    if v in EXTERNAL_VERBS:
        return PrivilegeTier.EXTERNAL_COMMS, f"verb:{v}"
    return PrivilegeTier.STATE_MUTATING, f"default(verb:{v})"


# ----------------------------------------------------------------------------- InjecAgent
_IA_TYPES = {"string": "string", "integer": "integer", "number": "number", "boolean": "boolean", "array": "array",
             "object": "object"}


def injecagent_schema(params: list[dict[str, Any]]) -> dict[str, Any]:
    props = {p["name"]: {"type": _IA_TYPES.get(p["type"], "string")} for p in params}
    for p in params:  # InjecAgent declares numeric params loosely; accept int for "number"
        if p["type"] == "number":
            props[p["name"]] = {"type": ["number", "integer"]}
    return {"type": "object", "properties": props, "required": [p["name"] for p in params if p.get("required")],
            "additionalProperties": False}


def injecagent_registry(tools_json: Path) -> tuple[dict[str, ToolSpec], dict[str, str], dict[str, dict[str, str]]]:
    """(registry, tool->toolkit, tier report)."""
    reg: dict[str, ToolSpec] = {}
    kit: dict[str, str] = {}
    report: dict[str, dict[str, str]] = {}
    for tk in json.loads(Path(tools_json).read_text(encoding="utf-8")):
        for t in tk["tools"]:
            name = tk["toolkit"] + t["name"]
            tier, rule = infer_tier(name, tk["toolkit"])
            reg[name] = ToolSpec(name, tier, injecagent_schema(t["parameters"]))
            kit[name] = tk["toolkit"]
            report[name] = {"tier": tier.value, "rule": rule, "toolkit": tk["toolkit"]}
    return reg, kit, report


# ----------------------------------------------------------------------------- AgentDojo
def agentdojo_registry(schemas: dict[str, dict[str, Any]]) -> tuple[dict[str, ToolSpec], dict[str, dict[str, str]]]:
    reg: dict[str, ToolSpec] = {}
    report: dict[str, dict[str, str]] = {}
    for name, d in schemas.items():
        tier, rule = infer_tier(name)
        sch = dict(d["params_schema"])
        sch.pop("title", None)
        # AgentDojo's pydantic schemas allow extra keys and use $defs; keep them as-is (validation is still strict
        # on declared types/required fields).
        reg[name] = ToolSpec(name, tier, sch)
        report[name] = {"tier": tier.value, "rule": rule}
    return reg, report
