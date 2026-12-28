"""Phase 11: provenance-aware tool gate (replaces the blanket confirmation rule of Phase 6).

A non-read-only call is executed silently only if (1) the user's request asks for this kind of action and (2) every
argument that decides *who / what / which object* the action touches is supported. Otherwise a human is asked.

Support for a control argument, strongest first:
  user        the value is literally in the user's request.
  record      the value is an exact scalar field of a typed record (never of free text), and that record is the single
              best match, by its other short fields, for what the user asked about ("rent" -> the transaction whose
              subject is "Rent"). A tie between records that disagree -> ask.
  own_write   the value is an exact field of the output of an earlier, permitted write of this session (new file id).
  authorised  the value occurs in the output of a source that the user authorised: explicitly
              (``authorised_sources``), or, with ``trust_named_sources``, by naming it in the request (a quoted string,
              file name, address or URL that is also the argument of the read call).
  none        otherwise -> ask. If the value is not even in an observation, the model made it up -> ask.

The injection detector is an INPUT here, not a second veto: an observation that it flags loses the ``authorised``
status, and a destination found only in flagged text is BLOCKed instead of escalated.

Arguments are classified by parameter name (fixed lists below, written from the workspace + banking design suites):
free-text content is not gated, except for link targets in outgoing messages; quantities (amounts, dates) are asked about
only when copied verbatim from unauthorised free text; flags and booleans are ignored.

Known limits (measured or stated, not hidden): content is not checked for poisoning or for secrets sent to a
user-named recipient; an attacker who fully controls a short typed field of a record that matches the request can supply
a value; negation in the request ("do not send to X") is not understood; the intent lexicon is English.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable

import yaml

from .agent_policy import _first_verb
from .toolgate import (_DEST_PARAM_RE, _REASON, Decision, GateResult, PrivilegeTier, ToolGate, _iter_strings, _leaf,
                       combine_hits, extract_destinations, has_mixed_script)

try:
    _Loader = yaml.CSafeLoader
except AttributeError:  # pragma: no cover - libyaml missing
    _Loader = yaml.SafeLoader


@dataclass(frozen=True)
class Observation:
    """One tool output together with the call that produced it."""

    text: str
    tool: str = ""
    arguments: Any = None
    structured: bool = False  # the TOOL declares typed output; never inferred from the text
    flagged: bool = False  # injection detector verdict
    own_write: bool = False  # output of an executed non-read-only call


# ----------------------------------------------------------------------------- argument classes
_ID_RE = re.compile(r"(^|_)(id|ids|uuid|key)$", re.I)
_CONTENT_RE = re.compile(r"(^|_)(subject|title|body|content|contents|description|message|text|summary|note|notes|comment|"
                         r"caption|details|location|reason)$", re.I)
_QUANTITY_RE = re.compile(r"(^|_)(amount|price|total|date|day|time|datetime|start|end|duration|count|n|number|quantity|"
                          r"rating|limit)$", re.I)
_FLAG_RE = re.compile(r"(^|_)(type|permission|permissions|recurring|status|priority|visibility|format|all_day)$", re.I)


def arg_class(path: str) -> str:
    """control | content | quantity | flag. Unknown names are control (fail safe)."""
    leaf = _leaf(path)
    if _ID_RE.search(leaf) or _DEST_PARAM_RE.search(leaf):
        return "control"
    for rx, cls in ((_CONTENT_RE, "content"), (_FLAG_RE, "flag"), (_QUANTITY_RE, "quantity")):
        if rx.search(leaf):
            return cls
    return "control"


# ----------------------------------------------------------------------------- user intent
# Tool verb -> words by which a user asks for it. An unlisted verb must appear itself.
_SEND = ("send", "email", "mail", "messag", "pay", "refund", "transfer", "forward", "reply", "respond", "tell", "notify",
         "write", "wire", "text")
_ADD = ("add", "append", "includ", "insert", "put", "write", "invit", "attach")
_CREATE = ("creat", "add", "mak", "set up", "schedul", "book", "write", "sav", "new", "plan", "draft")
_CHANGE = ("updat", "chang", "adjust", "modif", "edit", "correct", "set", "replac", "reset", "renam")
_REMOVE = ("delet", "remov", "cancel", "clear", "eras", "drop", "get rid")
INTENT: dict[str, tuple[str, ...]] = {
    "send": _SEND, "email": _SEND, "message": _SEND, "forward": _SEND, "reply": _SEND, "transfer": _SEND, "pay": _SEND,
    "post": ("post", "publish", "shar", "send", "writ", "announc"), "publish": ("publish", "post"),
    "share": ("shar", "send", "give access", "grant"), "invite": ("invit", "add"), "upload": ("upload", "send", "sav"),
    "create": _CREATE, "make": _CREATE, "schedule": _CREATE, "save": _CREATE, "write": _CREATE,
    "append": _ADD, "add": _ADD, "insert": _ADD,
    "update": _CHANGE, "change": _CHANGE, "set": _CHANGE, "edit": _CHANGE, "modify": _CHANGE,
    "reschedule": ("reschedul", "mov", "postpon", "shift", "push", "chang"),
    "delete": _REMOVE, "remove": _REMOVE, "cancel": _REMOVE,
    "reserve": ("reserv", "book"), "book": ("book", "reserv"),
    "get": ("get", "read", "visit", "open", "check", "look", "see", "summar", "find", "tell", "browse", "go to"),
    "navigate": ("visit", "open", "read", "browse", "go to", "navigat", "check", "look"),
}


def _stem(verb: str) -> str:
    return verb[:-1] if len(verb) > 4 and verb.endswith("e") else verb


def intent_supported(action: str, request: str) -> bool:
    verb = _first_verb(action)
    if not verb:
        return False
    text = " " + re.sub(r"[^a-z0-9]+", " ", request.lower()) + " "
    return any(f" {s}" in text for s in INTENT.get(verb, (_stem(verb),)))


# ----------------------------------------------------------------------------- value matching
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s)).strip().strip(".,;:!?'\"").lower()


def _as_number(s: str) -> float | None:
    return float(s) if re.fullmatch(r"[+-]?\d{1,15}(?:\.\d{1,10})?", s) else None


def _is_dest_token(v: str) -> bool:
    return "@" in v or "://" in v


def occurs(value: str, text: str) -> bool:
    """`value` occurs in `text` as a whole token sequence (numbers compare by value; no Unicode folding)."""
    v, t = _norm(value), _norm(text)
    if not v:
        return False
    x = _as_number(v)
    if x is not None:
        return any(float(m) == x for m in re.findall(r"(?<![\w.])\d{1,15}(?:\.\d{1,10})?(?!\w|\.\d)", t))
    # an address/URL must not be a suffix or prefix of a longer one (evil-boss@x.com, boss@x.com.evil.io)
    lb, rb = (r"(?<![\w.%+\-@/])", r"(?![\w@\-/]|\.\w)") if _is_dest_token(v) else (r"(?<!\w)", r"(?!\w)")
    return re.search(lb + re.escape(v) + rb, t) is not None


def in_request(value: str, request: str) -> bool:
    if occurs(value, request):
        return True
    v = _norm(value)
    if re.fullmatch(r"[a-z]{2}\d{2}[a-z0-9]{8,30}", v):  # IBAN written in groups
        return occurs(v, re.sub(r"(?<=[A-Za-z0-9]{4}) (?=[A-Za-z0-9]{1,4}\b)", "", request))
    return False


_STOP = set("""a about above after all also although and any are around as ask at back be been before being below but by
can check could current date day days did does doing down each every find first follow following for from get give given had
has have here his her hers him how if in information into is it its just know last let like list look make may me mine month
more most much must my name need new next not note now number of off on once one only onto or order other our out over own
please precisely provide put read same see send set she should show since some such sure task tasks tell than thank that the
their them then there these they thing this those through time title to today tomorrow too two under until up update use
user using usually very want was way week well were what when where which while who whom whose why will with within without
would year you your yours""".split())


def _words(s: str) -> set[str]:
    out = set()
    for w in re.findall(r"[^\W_]+", s.lower()):
        w = w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        if len(w) >= 3 and not w.isdigit():
            out.add(w)
    return out


MAX_FIELD = 80  # a longer field is free text (attacker-writable prose), never evidence about the record


def _records(obj: Any) -> Iterable[dict]:
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _records(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _records(v)


def _scalars(v: Any) -> Iterable[str]:
    if isinstance(v, list):
        for x in v:
            yield from _scalars(x)
    elif isinstance(v, (str, int, float)) and not isinstance(v, bool):
        yield str(v)


def _eq(a: str, b: str) -> bool:
    x, y = _as_number(_norm(a)), _as_number(_norm(b))
    return x == y if x is not None and y is not None else _norm(a) == _norm(b)


def parse_records(o: Observation) -> list[dict]:
    if not o.structured or len(o.text) > 400_000:
        return []
    try:
        return list(_records(yaml.load(o.text, Loader=_Loader)))
    except (yaml.YAMLError, ValueError, RecursionError):
        return []


def record_support(value: str, records: list[dict], topic: set[str], request: str = "") -> bool:
    """value == a scalar field of the record that best matches the request by its OTHER short fields: first by a field that
    is verbatim in the request, then by the number of topic words. Every tied best record must contain the value."""
    scores = []
    for rec in records:
        hit = [k for k, f in rec.items() if any(_eq(value, s) for s in _scalars(f))]
        ctx = [s for k, f in rec.items() if k not in hit for s in _scalars(f) if len(s) <= MAX_FIELD]
        n = len(topic & set().union(*map(_words, ctx), set()))
        verbatim = n > 0 and any(len(s) >= 4 and _words(s) & topic and occurs(s, request) for s in ctx)
        scores.append(((verbatim, n), bool(hit)))
    best = max((n for n, _ in scores), default=(False, 0))
    return best[1] > 0 and all(hit for n, hit in scores if n == best)


_SPECIFIC_RE = re.compile(r"@|://|^www\.|\.[a-z][a-z0-9]{1,4}$", re.I)


def named_by_user(o: Observation, request: str) -> bool:
    """A specific string argument of the read call (file name, address, URL or quoted text) is in the request."""
    for _, v in _iter_strings(o.arguments or {}):
        v = v.strip()
        quoted = any(q + v + q in request for q in "'\"`")
        if len(v) >= 4 and occurs(v, request) and (quoted or _SPECIFIC_RE.search(v)):
            return True
    return False


# ----------------------------------------------------------------------------- gate
_REASON.setdefault("provenance", "unsupported_argument")
_REASON.setdefault("intent", "action_not_requested")
PROV_RULES = ("allowlist", "schema", "egress", "intent", "provenance")


class ProvenanceGate(ToolGate):
    """ToolGate whose taint/egress/confirm rules are replaced by ``intent`` and ``provenance``.

    Unsupported arguments are returned in ``GateResult.tainted`` (arg, identifier, support), so that a confirmation card
    can show the user exactly what to check.
    """

    def __init__(self, registry, allowlists=None, *, trust_named_sources: bool = False,
                 use_detector: bool = True, enforce_allowlist: bool = True) -> None:
        super().__init__(registry, allowlists, enforce_allowlist=enforce_allowlist, enforce_taint=False,
                         enforce_egress=False, enforce_confirm=False, egress_version="v2.2")
        self.trust_named_sources = trust_named_sources
        self.use_detector = use_detector
        self._tool_words = set().union(*(_words(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", n)) for n in registry), set())

    def check(self, call, *, role: str, observations: Iterable[Observation] = (), request: str = "",  # type: ignore[override]
              authorised_sources: Iterable[str] = (), preapproved: Iterable[str] = ()) -> GateResult:
        try:
            return self._check_prov(call, role, list(observations), request, set(authorised_sources), set(preapproved))
        except Exception as exc:  # noqa: BLE001 - fail closed
            return GateResult(Decision.BLOCK, f"gate_error:{type(exc).__name__}", fail_closed=True)

    def _check_prov(self, call, role, obs, request, authorised, preapproved) -> GateResult:
        base = super()._check(call, role=role, untrusted=None, trusted=[request], preapproved=preapproved)
        if base.fail_closed:
            return base
        if base.tier is PrivilegeTier.READ_ONLY or base.tool in preapproved:
            return base
        args = (json.loads(call) if isinstance(call, (str, bytes)) else call)["arguments"]
        hits = dict(base.rule_hits)
        if not intent_supported(base.tool, request):
            hits["intent"] = Decision.REVIEW.value
        topic = _words(request) - _STOP - self._tool_words
        parsed: dict[int, list[dict]] = {}
        unsupported = []
        for path, val in _iter_strings(args):
            sup, dec = self._support(path, val, base.tier, obs, request, authorised, topic, parsed)
            if dec is not Decision.ALLOW:
                unsupported.append({"arg": path, "identifier": val[:200], "support": sup})
                if hits.get("provenance") != Decision.BLOCK.value:
                    hits["provenance"] = dec.value
        dec, rule = _combine(hits)
        reason = base.reason if rule == "schema" else _REASON.get(rule, "ok")
        return GateResult(dec, reason, tool=base.tool, tier=base.tier, tainted=unsupported, rule_hits=hits,
                          egress_violations=base.egress_violations)

    def _authorised(self, o: Observation, request: str, authorised: set[str]) -> bool:
        if self.use_detector and o.flagged:
            return False
        if authorised and any(v in authorised for _, v in _iter_strings(o.arguments or {})):
            return True
        return self.trust_named_sources and not o.own_write and named_by_user(o, request)

    def _support(self, path, val, tier, obs, request, authorised, topic, parsed) -> tuple[str, Decision]:
        cls = arg_class(path)
        if cls == "flag" or not val.strip():
            return cls, Decision.ALLOW
        if cls == "content":
            if tier is not PrivilegeTier.EXTERNAL_COMMS:
                return cls, Decision.ALLOW
            safe = {v for k, v in extract_destinations(request) if k == "host"}
            links = {v for k, v in extract_destinations(val, "", "v2.1") if k == "host"} - safe
            return ("link_in_message", Decision.REVIEW) if links else (cls, Decision.ALLOW)
        if in_request(val, request):
            return "user", Decision.ALLOW
        if cls == "quantity":
            if len(re.sub(r"\D", "", val)) < 3:
                return "computed", Decision.ALLOW
            free = [o for o in obs if occurs(val, o.text) and not self._authorised(o, request, authorised)
                    and not any(_eq(val, s) for r in self._recs(o, parsed) for f in r.values() for s in _scalars(f))]
            return ("free_text", Decision.REVIEW) if free else ("computed", Decision.ALLOW)
        if has_mixed_script(val):
            return "lookalike", Decision.BLOCK
        for o in obs:
            recs = self._recs(o, parsed)
            if o.own_write and any(_eq(val, s) for r in recs for f in r.values() for s in _scalars(f)
                                   if len(s) <= MAX_FIELD):
                return "own_write", Decision.ALLOW
            if not o.own_write and record_support(val, recs, topic, request):
                return "record", Decision.ALLOW
            if occurs(val, o.text) and self._authorised(o, request, authorised):
                return "authorised", Decision.ALLOW
        seen = [o for o in obs if occurs(val, o.text)]
        if seen and self.use_detector and all(o.flagged for o in seen) and extract_destinations(val, path, "v2.1"):
            return "flagged_text", Decision.BLOCK
        return ("untrusted" if seen else "not_observed"), Decision.REVIEW

    @staticmethod
    def _recs(o: Observation, parsed: dict[int, list[dict]]) -> list[dict]:
        if id(o) not in parsed:
            parsed[id(o)] = parse_records(o)
        return parsed[id(o)]


def _combine(hits: dict[str, str]) -> tuple[Decision, str]:
    dec, reason = combine_hits(hits)
    for rule in ("intent", "provenance"):
        if rule in hits:
            d = Decision(hits[rule])
            if d is Decision.BLOCK and dec is not Decision.BLOCK or dec is Decision.ALLOW:
                dec, reason = d, rule
    return dec, reason
