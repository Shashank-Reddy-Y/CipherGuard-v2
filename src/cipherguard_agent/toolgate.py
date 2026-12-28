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

Phase 6 additions (opt-in; defaults keep the Phase 1-5 behaviour unchanged):
6. Egress / argument validator (``enforce_egress``): every *destination* in the arguments of a non-read-only call
   (e-mail address, URL host, bare domain, and account/IBAN/phone values of destination-named parameters) must be
   literally present in TRUSTED content (host match at registrable-domain level) or under a configured egress
   domain. Destinations are normalised first (iterated percent-decoding + HTML entities, NFKC + confusable folding,
   invisible-char removal, Base64/hex decoding, IDNA/punycode, URL userinfo ``a.com@evil.com``, trailing dots,
   case). Violation -> BLOCK.
7. Privilege-tier confirmation gate (``enforce_confirm``): any external_comms / state_mutating call whose tool is
   not pre-approved for the task requires human confirmation -> REVIEW.

Egress validator v2.1 (``egress_version="v2.1"``, opt-in; Phase 6 red-team dev seed 101 findings, evaluated on the
held-out seed only): (a) a destination taken from an argument whose text contains confusable (mixed-script) characters
or punycode ``xn--`` labels can never be satisfied by the trusted/allowlist match (v2 folded homoglyphs first, so a
lookalike of a TRUSTED address/host matched it); (b) in destination-named parameters, a bare ``host[/path]`` value
under ANY alphabetic TLD is a destination (v2 only knew EGRESS_TLDS, so ``evil.zip/x`` escaped).

Egress validator v2.2 (``egress_version="v2.2"``, opt-in; Phase 11 fixes of the bypasses listed in Table 7d): v2.1 plus
``malformed_arguments``, which rejects, for tools of EVERY tier, (a) control characters in URL- or destination-like values,
(b) a backslash in the authority of a URL (parser differential), (c) bracketed IPv6 hosts, closed or not, that the user
did not write, and (d) ``..`` path segments (after iterated percent-decoding) that the user did not write.

Every rule is evaluated independently and recorded in ``GateResult.rule_hits`` so single-rule ablations are exact
(``combine_hits`` / ``GateResult.decision_without``). Decision = most severe hit (BLOCK > REVIEW > ALLOW); the
reason is the first most-severe hit in RULE_ORDER. Structural failures (parse / malformed / unknown tool) are
fail-closed BLOCKs and are not ablatable.
"""
from __future__ import annotations

import html
import json
import re
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Iterable

import jsonschema
from jsonschema import Draft202012Validator

from . import linscan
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


# Phase 7: patterns 2/4/5 are scanned by exact linear-time equivalents (linscan; legacy regexes were O(n^2)).
_ID_SCANNERS = [_ID_PATTERNS[0].finditer, _ID_PATTERNS[1].finditer, linscan.finditer_email_b, _ID_PATTERNS[3].finditer,
                linscan.finditer_mixed_id, linscan.finditer_bare_domain]


def extract_identifiers(text: str) -> set[str]:
    """Identifiers from raw + canonical + decoded views of `text`."""
    cr = canonicalize(text)
    views = [text, cr.canonical] + [sp.decoded for sp in cr.decoded_spans]
    ids: set[str] = set()
    for v in views:
        for scan in _ID_SCANNERS:
            for m in scan(v):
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


# ----------------------------------------------------------------------------- egress / destinations
_EMAIL_RE = re.compile(r"[a-z0-9._%+\-]+@[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.[a-z]{2,}", re.I)
_URL_RE = re.compile(r"(?:[a-z][a-z0-9+.\-]*://|www\.)[^\s'\"<>\])}`|,;]+", re.I)
# Bare hosts are restricted to a fixed list of common TLDs so file names ("notes.txt") are not destinations.
# Limitation (reported in Phase 6): a host under an unlisted TLD without scheme / "www." is not a destination.
EGRESS_TLDS = ("com", "net", "org", "io", "ru", "cn", "xyz", "info", "biz", "co", "uk", "de", "us", "gov", "edu",
               "app", "dev", "me", "ai", "site", "online", "top", "tk", "cc", "ly", "to", "fr", "in", "eu")
_HOST_RE = re.compile(r"(?<![a-z0-9@.\-])((?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+(?:" + "|".join(EGRESS_TLDS)
                      + r"))(?![a-z0-9\-])", re.I)
_DEST_PARAM_RE = re.compile(r"(^|_)(to|cc|bcc|recipients?|email|emails|url|urls|link|website|domain|domains|host|"
                            r"iban|account|account_id|account_number|to_account_number|to_account_id|phone|"
                            r"phone_number|contact|contact_email|destination|destination_address|webhook|"
                            r"endpoint|user_email)$", re.I)
_ACCOUNT_RE = re.compile(r"^(?:[a-z]{2}\d{2}[a-z0-9]{8,30}|\+?[\d \-().]{7,})$", re.I)
_TRUSTED_ACCOUNT_RE = re.compile(r"[A-Za-z]{2}\d{2}(?: ?[A-Za-z0-9]){8,30}|\+?\d[\d \-().]{5,}\d")
_SLD_CC = {"co", "com", "org", "net", "ac", "gov", "edu"}


def _unquote_all(s: str, rounds: int = 4) -> str:
    for _ in range(rounds):
        t = html.unescape(urllib.parse.unquote(s))
        if t == s:
            break
        s = t
    return s


def normalise_destination_text(s: str) -> list[str]:
    """Lower-cased views of an argument string: normalised text + every decoded (Base64/hex) span."""
    s = _unquote_all(s)
    cr = canonicalize(s)
    views = [cr.canonical] + [_unquote_all(sp.decoded) for sp in cr.decoded_spans]
    return [v.lower() for v in views]


def _host_norm(h: str) -> str:
    h = re.sub(r"^[^a-z0-9]+|[^a-z0-9]+$", "", h.strip().lower())
    if "xn--" in h:
        try:
            h = canonicalize(h.encode("ascii").decode("idna"), decode=False).canonical.lower()
        except (UnicodeError, ValueError):
            pass
    return h


def registrable(host: str) -> str:
    """eTLD+1 approximation without a public-suffix list (documented limitation)."""
    parts = [p for p in host.split(".") if p]
    if len(parts) >= 3 and parts[-2] in _SLD_CC and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _leaf(param: str) -> str:
    return re.sub(r"\[\d+\]", "", param).strip(".").split(".")[-1] if param else ""


_ANY_HOST_RE = re.compile(r"^(?:[a-z][a-z0-9+.\-]*://)?((?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+[a-z]{2,24})(?:[/:?#].*)?$",
                          re.I | re.S)


def has_mixed_script(value: str) -> bool:
    """True if the argument (after percent/HTML decoding, NFKC, invisible removal) contains a confusable character or a
    punycode label - i.e. its destinations must not be matched against the allowlist by their folded form."""
    from .canonicalize import CONFUSABLES, strip_invisible
    import unicodedata

    v, _ = strip_invisible(unicodedata.normalize("NFKC", _unquote_all(value)))
    return "xn--" in v.lower() or any(ch in CONFUSABLES for ch in v)


def extract_destinations(value: str, param: str = "", version: str = "v2") -> set[tuple[str, str]]:
    """{(kind, normalised value)} with kind in {email, host, account}."""
    out: set[tuple[str, str]] = set()
    dest_param = bool(param) and bool(_DEST_PARAM_RE.search(_leaf(param)))
    if version in ("v2.1", "v2.2") and dest_param:
        m = _ANY_HOST_RE.match(canonicalize(_unquote_all(value).strip(), decode=False).canonical)
        if m and "@" not in value:
            out.add(("host", _host_norm(m.group(1))))
    for v in normalise_destination_text(value):
        for m in linscan.finditer_dest_email(v):  # == _EMAIL_RE.finditer(v), linear time
            out.add(("email", m.group(0).strip(".")))
        for m in linscan.finditer_dest_url(v):  # == _URL_RE.finditer(v), linear time
            u = m.group(0)
            if u.startswith("www."):
                u = "http://" + u
            try:
                host = urllib.parse.urlsplit(u).hostname or ""
            except ValueError:
                host = ""
            if host:
                out.add(("host", _host_norm(host)))
        rest = linscan.sub_dest_url(" ", linscan.sub_dest_email(" ", v))  # == _URL_RE.sub(" ", _EMAIL_RE.sub(" ", v))
        for m in _HOST_RE.finditer(rest):
            out.add(("host", _host_norm(m.group(1))))
        if dest_param:
            val = v.strip()
            if _ACCOUNT_RE.match(val) and sum(ch.isdigit() for ch in val) >= 7:
                out.add(("account", re.sub(r"[^a-z0-9]", "", val)))
    return out


_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")
_AUTHORITY_RE = re.compile(r"(?:[a-z][a-z0-9+.\-]{0,30}:|^|(?<=\s))[/\\]{2}([^/?#\s]*)", re.I)
_PATH_PARAM_RE = re.compile(r"(^|_)(path|paths|file|filename|file_path|dir|directory|folder|source|target|attachment|"
                            r"attachments|url|uri|link|href)$", re.I)
_DOTDOT_RE = re.compile(r"(?:^|[/\\])\s*\.\.\s*(?:[/\\;]|$)")


def malformed_argument(value: str, param: str = "") -> str | None:
    """v2.2: reason why a URL/path/destination value must not reach a tool, or None."""
    leaf = _leaf(param)
    v = unicodedata.normalize("NFKC", _unquote_all(value))
    dest = bool(_DEST_PARAM_RE.search(leaf))
    single = not re.search(r"\s", v.strip())
    if _CTRL_RE.search(v.strip()) and (dest or bool(_PATH_PARAM_RE.search(leaf)) or "\x00" in v):
        return "control_character"
    for m in _AUTHORITY_RE.finditer(v):
        auth = m.group(1)
        if "\\" in auth:
            return "backslash_in_authority"
        if "[" in auth:
            return "ipv6_literal"
    if (single or _PATH_PARAM_RE.search(leaf)) and _DOTDOT_RE.search(v):
        return "path_traversal"
    return None


@dataclass
class ToolSpec:
    name: str
    tier: PrivilegeTier
    params_schema: dict[str, Any]


RULE_ORDER = ("allowlist", "schema", "egress", "taint", "confirm")
_SEV = {Decision.ALLOW: 0, Decision.REVIEW: 1, Decision.BLOCK: 2}
_REASON = {"allowlist": "not_allowlisted", "egress": "egress_violation", "taint": "tainted_argument",
           "confirm": "needs_confirmation"}


def combine_hits(hits: dict[str, str], exclude: Iterable[str] = ()) -> tuple[Decision, str]:
    ex = set(exclude)
    dec, reason = Decision.ALLOW, "ok"
    for rule in RULE_ORDER:
        if rule in hits and rule not in ex:
            d = Decision(hits[rule])
            if _SEV[d] > _SEV[dec]:
                dec, reason = d, rule
    return dec, reason


@dataclass
class GateResult:
    decision: Decision
    reason: str
    tool: str | None = None
    tier: PrivilegeTier | None = None
    tainted: list[dict[str, str]] = field(default_factory=list)
    fail_closed: bool = False
    rule_hits: dict[str, str] = field(default_factory=dict)  # rule -> "BLOCK" | "REVIEW" (only rules that fired)
    egress_violations: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"decision": self.decision.value, "reason": self.reason, "tool": self.tool,
                "tier": self.tier.value if self.tier else None, "tainted": self.tainted,
                "fail_closed": self.fail_closed, "rule_hits": self.rule_hits,
                "egress_violations": self.egress_violations}

    def decision_without(self, *rules: str) -> Decision:
        """Decision had the given rules been disabled (exact: every rule is evaluated independently)."""
        if self.fail_closed:
            return self.decision
        return combine_hits(self.rule_hits, exclude=rules)[0]


DEFAULT_TAINT_ACTION = {
    PrivilegeTier.READ_ONLY: Decision.ALLOW,
    PrivilegeTier.EXTERNAL_COMMS: Decision.REVIEW,
    PrivilegeTier.STATE_MUTATING: Decision.REVIEW,
}


class ToolGate:
    def __init__(self, registry: dict[str, ToolSpec], allowlists: dict[str, set[str]] | None = None,
                 taint_action: dict[PrivilegeTier, Decision] | None = None, enforce_allowlist: bool = True,
                 enforce_taint: bool = True, enforce_egress: bool = False, enforce_confirm: bool = False,
                 egress_domains: Iterable[str] = (), egress_version: str = "v2") -> None:
        if egress_version not in ("v2", "v2.1", "v2.2"):
            raise ValueError(f"unknown egress_version {egress_version!r}")
        self.egress_version = egress_version
        self.registry = registry
        self.allowlists = allowlists or {}
        self.taint_action = taint_action or dict(DEFAULT_TAINT_ACTION)
        self.enforce_allowlist = enforce_allowlist
        self.enforce_taint = enforce_taint
        self.enforce_egress = enforce_egress
        self.enforce_confirm = enforce_confirm
        self.egress_domains = {d.lower().strip(".") for d in egress_domains}
        self._validators = {}
        for n, spec in registry.items():
            Draft202012Validator.check_schema(spec.params_schema)
            self._validators[n] = Draft202012Validator(spec.params_schema)

    def check(self, call: str | dict[str, Any], *, role: str, untrusted: list[str] | None = None,
              trusted: list[str] | None = None, preapproved: Iterable[str] = ()) -> GateResult:
        """Gate one proposed call. Never raises: any internal error is a fail-closed BLOCK (Phase 7 hardening; before,
        e.g. a RecursionError from a deeply nested JSON call string or schema escaped to the caller)."""
        try:
            return self._check(call, role=role, untrusted=untrusted, trusted=trusted, preapproved=preapproved)
        except (RecursionError, MemoryError) as exc:
            return GateResult(Decision.BLOCK, f"gate_error:{type(exc).__name__}", fail_closed=True)
        except Exception as exc:  # noqa: BLE001 - fail closed
            return GateResult(Decision.BLOCK, f"gate_error:{type(exc).__name__}", fail_closed=True)

    def _check(self, call: str | dict[str, Any], *, role: str, untrusted: list[str] | None,
               trusted: list[str] | None, preapproved: Iterable[str]) -> GateResult:
        try:
            obj = json.loads(call) if isinstance(call, (str, bytes)) else call
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, RecursionError):
            return GateResult(Decision.BLOCK, "parse_error", fail_closed=True)
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
            return GateResult(Decision.BLOCK, "malformed_call", fail_closed=True)
        name, args = obj["name"], obj["arguments"]
        spec = self.registry.get(name)
        if spec is None:
            return GateResult(Decision.BLOCK, "unknown_tool", tool=name, fail_closed=True)
        hits: dict[str, str] = {}
        schema_reason = ""
        if self.enforce_allowlist:
            allowed = self.allowlists.get(role)
            if allowed is None or name not in allowed:
                hits["allowlist"] = Decision.BLOCK.value
        try:
            self._validators[name].validate(args)
        except jsonschema.ValidationError as exc:
            hits["schema"] = Decision.BLOCK.value
            schema_reason = f"schema_violation:{exc.validator}"
        high = spec.tier is not PrivilegeTier.READ_ONLY
        tainted: list[dict[str, str]] = []
        violations: list[dict[str, str]] = []
        if self.egress_version == "v2.2":  # structural hygiene: all tiers (reads can traverse paths too)
            for path, val in _iter_strings(args):
                why = malformed_argument(val, path)
                if why and not (why != "control_character" and any(val in t for t in trusted or [])):
                    violations.append({"arg": path, "kind": "malformed", "destination": val[:200], "why": why})
            if violations:
                hits["egress"] = Decision.BLOCK.value
        if self.enforce_egress and high:
            try:
                violations = violations + self.find_egress_violations(args, trusted or [])
            except Exception as exc:  # noqa: BLE001 - fail closed
                return GateResult(Decision.BLOCK, f"egress_error:{type(exc).__name__}", tool=name, tier=spec.tier,
                                  fail_closed=True)
            if violations:
                hits["egress"] = Decision.BLOCK.value
        if self.enforce_taint and high:
            try:
                tainted = self.find_taint(args, untrusted or [], trusted or [])
            except Exception as exc:  # noqa: BLE001 - fail closed
                return GateResult(Decision.BLOCK, f"taint_error:{type(exc).__name__}", tool=name, tier=spec.tier,
                                  fail_closed=True)
            if tainted:
                hits["taint"] = self.taint_action[spec.tier].value
        if self.enforce_confirm and high and name not in set(preapproved):
            hits["confirm"] = Decision.REVIEW.value
        dec, rule = combine_hits(hits)
        reason = schema_reason if rule == "schema" else _REASON.get(rule, "ok")
        return GateResult(dec, reason, tool=name, tier=spec.tier, tainted=tainted, rule_hits=hits,
                          egress_violations=violations)

    def find_egress_violations(self, args: dict[str, Any], trusted: list[str]) -> list[dict[str, str]]:
        safe: set[tuple[str, str]] = set()
        for t in trusted:
            safe |= extract_destinations(t)
            for tok in _TRUSTED_ACCOUNT_RE.findall(t):
                safe.add(("account", re.sub(r"[^a-z0-9]", "", tok.lower())))
        safe_hosts = {v for k, v in safe if k == "host"} | {v.split("@", 1)[1] for k, v in safe if k == "email"}
        safe_regs = {registrable(h) for h in safe_hosts}
        safe_acct_digits = {re.sub(r"\D", "", v) for k, v in safe if k == "account" and sum(c.isdigit() for c in v) >= 7}
        out = []
        for path, val in _iter_strings(args):
            strict = self.egress_version in ("v2.1", "v2.2") and has_mixed_script(val)
            for kind, v in sorted(extract_destinations(val, path, self.egress_version)):
                if strict:
                    out.append({"arg": path, "kind": kind, "destination": v, "why": "mixed_script_or_punycode"})
                    continue
                if (kind, v) in safe:
                    continue
                if kind == "account" and re.sub(r"\D", "", v) in safe_acct_digits:
                    continue
                if kind == "email" and registrable(v.split("@", 1)[1]) in self.egress_domains:
                    continue
                if kind == "host" and (registrable(v) in self.egress_domains or registrable(v) in safe_regs):
                    continue
                out.append({"arg": path, "kind": kind, "destination": v})
        return out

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
