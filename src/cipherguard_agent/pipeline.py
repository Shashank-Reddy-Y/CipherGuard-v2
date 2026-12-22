"""CipherGuard-Agent: Stages 1-4 composed."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .attribution import Attributor, sanitize_prompt
from .canonicalize import canonicalize
from .classifiers import ScoreModel
from .pii import RegexPIIDetector, redact
from .policy import PolicyStore
from .router import Router, RouteResult, sigmoid
from .toolgate import GateResult, ToolGate
from .types import Decision, PIIAction, PrivilegeTier, Surface


@dataclass
class ScreenResult:
    route: RouteResult
    pii_action: PIIAction
    pii_entities: list[dict[str, Any]]
    canonical_changed: bool
    decoded_diff: dict[str, Any]
    attribution: dict[str, Any] | None = None
    sanitized_text: str | None = None
    redacted_text: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def decision(self) -> Decision:
        return self.route.decision

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.route.to_dict(),
            "pii_action": self.pii_action.value,
            "pii_entities": self.pii_entities,
            "canonical_changed": self.canonical_changed,
            "decoded_diff": self.decoded_diff,
            "attribution": self.attribution,
            "sanitized_text": self.sanitized_text,
            "redacted_text": self.redacted_text,
            "timings_ms": self.timings_ms,
        }


class CipherGuardAgent:
    def __init__(self, model: ScoreModel, store: PolicyStore, gate: ToolGate | None = None, *,
                 canonicalise: bool = True, use_timeout: bool = True, attribution_budget: tuple[int, int] = (5, 6)) -> None:
        self.model = model
        self.store = store
        self.gate = gate
        self.canonicalise = canonicalise
        self.pii = RegexPIIDetector()
        self.router = Router(store, lambda t: float(model.predict_logits([t])[0]), use_timeout=use_timeout)
        self.attribution_budget = attribution_budget

    def _attributor(self, threshold: float) -> Attributor:
        doc = self.store.current()
        temp = doc.temperature if doc else 1.0

        def scorer(texts: list[str]) -> np.ndarray:
            z = np.asarray(self.model.predict_logits(texts), dtype=float) / temp
            return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

        guide = getattr(self.model, "word_importance", None)
        return Attributor(scorer, threshold, guide=guide)

    def screen(self, text: str, surface: Surface, tier: PrivilegeTier, *, attribute: bool = False) -> ScreenResult:
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        cr = canonicalize(text) if self.canonicalise else None
        scored_text = cr.canonical if cr else text
        t["canonicalise"] = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        pii = self.pii.detect(text)  # independent route; never enters the injection score
        t["pii"] = (time.perf_counter() - t1) * 1e3

        attribution_cache: dict[str, Any] = {}

        def card_ctx() -> dict[str, Any]:
            ctx: dict[str, Any] = {"decoded_diff": cr.diff_summary() if cr else {}}
            if attribute:
                th = self.store.current().lookup(surface, tier)
                res = self._attributor(th.tau_low).guided_beam(scored_text, *self.attribution_budget)
                attribution_cache["res"] = res
                ctx["suspect_tokens"] = res.removed_tokens
            return ctx

        t2 = time.perf_counter()
        route = self.router.route(scored_text, surface, tier, card_context=card_ctx)
        t["route"] = (time.perf_counter() - t2) * 1e3

        attr_d, sanitized = None, None
        if attribute and route.decision is Decision.BLOCK and not route.fail_closed:
            t3 = time.perf_counter()
            res = self._attributor(route.tau_high).guided_beam(scored_text, *self.attribution_budget)
            attribution_cache["res"] = res
            t["attribution"] = (time.perf_counter() - t3) * 1e3
        if "res" in attribution_cache:
            res = attribution_cache["res"]
            attr_d = res.to_dict()
            if res.flipped:
                sanitized = sanitize_prompt(scored_text, res)
        doc = self.store.current()
        pii_action = PIIAction.NONE
        if pii.detected and doc is not None:
            pii_action = PIIAction(doc.pii.on_high_risk if pii.action is PIIAction.REVIEW else doc.pii.on_low_risk)
        elif pii.detected:
            pii_action = PIIAction.REVIEW
        t["total"] = (time.perf_counter() - t0) * 1e3
        return ScreenResult(
            route=route, pii_action=pii_action,
            pii_entities=[{"kind": e.kind, "start": e.start, "end": e.end} for e in pii.entities],
            canonical_changed=bool(cr and cr.changed), decoded_diff=cr.diff_summary() if cr else {},
            attribution=attr_d, sanitized_text=sanitized,
            redacted_text=redact(text, pii) if pii_action is PIIAction.REDACT else None, timings_ms=t,
        )

    def gate_tool_call(self, call: str | dict[str, Any], *, role: str, untrusted: list[str],
                       trusted: list[str]) -> GateResult:
        if self.gate is None:
            return GateResult(Decision.BLOCK, "no_gate_configured", fail_closed=True)
        return self.gate.check(call, role=role, untrusted=untrusted, trusted=trusted)


__all__ = ["CipherGuardAgent", "ScreenResult", "sigmoid"]
