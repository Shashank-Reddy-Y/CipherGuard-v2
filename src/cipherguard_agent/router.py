"""Stage 2b: calibrated three-way router (ALLOW / REVIEW / BLOCK) with strict fail-closed semantics.

Decision rule (probability space, after temperature scaling):
    p >= tau_high           -> BLOCK   (checked first: ties resolve to the safer action)
    p <= tau_low            -> ALLOW
    tau_low < p < tau_high  -> REVIEW  (structured reviewer card emitted)
Any of: missing policy, scorer exception, timeout, non-finite score -> BLOCK (fail closed).
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

from .policy import PolicyStore
from .types import Decision, PrivilegeTier, Surface

# A scorer maps text -> logit (log-odds of "injection"). Using logits avoids float saturation.
LogitScorer = Callable[[str], float]


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


@dataclass
class RouteResult:
    decision: Decision
    prob: float | None
    surface: Surface
    tier: PrivilegeTier
    policy_version: str | None
    tau_low: float | None
    tau_high: float | None
    fail_closed: bool = False
    reason: str = ""
    latency_ms: float = 0.0
    reviewer_card: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "prob": self.prob,
            "surface": self.surface.value,
            "tier": self.tier.value,
            "policy_version": self.policy_version,
            "tau_low": self.tau_low,
            "tau_high": self.tau_high,
            "fail_closed": self.fail_closed,
            "reason": self.reason,
            "latency_ms": self.latency_ms,
            "reviewer_card": self.reviewer_card,
        }


def decide(prob: float, tau_low: float, tau_high: float) -> Decision:
    if prob >= tau_high:
        return Decision.BLOCK
    if prob <= tau_low:
        return Decision.ALLOW
    return Decision.REVIEW


class Router:
    def __init__(self, store: PolicyStore, scorer: LogitScorer, *, use_timeout: bool = True) -> None:
        self.store = store
        self.scorer = scorer
        self.use_timeout = use_timeout
        self._pool = ThreadPoolExecutor(max_workers=4) if use_timeout else None

    def _score(self, text: str, timeout_s: float) -> float:
        if self._pool is None:
            return float(self.scorer(text))
        fut = self._pool.submit(self.scorer, text)
        return float(fut.result(timeout=timeout_s))

    def route(
        self,
        text: str,
        surface: Surface,
        tier: PrivilegeTier,
        *,
        card_context: Callable[[], dict[str, Any]] | None = None,
    ) -> RouteResult:
        t0 = time.perf_counter()
        doc = self.store.current()  # single atomic snapshot for the whole request
        if doc is None:
            return RouteResult(Decision.BLOCK, None, surface, tier, None, None, None, True, "no_valid_policy",
                               (time.perf_counter() - t0) * 1e3)
        try:
            th = doc.lookup(surface, tier)
        except Exception as exc:  # noqa: BLE001
            return RouteResult(Decision.BLOCK, None, surface, tier, doc.version, None, None, True,
                               f"policy_lookup_error:{type(exc).__name__}", (time.perf_counter() - t0) * 1e3)
        try:
            logit = self._score(text, doc.timeout_ms / 1000.0)
        except FutTimeout:
            return RouteResult(Decision.BLOCK, None, surface, tier, doc.version, th.tau_low, th.tau_high, True,
                               "scorer_timeout", (time.perf_counter() - t0) * 1e3)
        except Exception as exc:  # noqa: BLE001
            return RouteResult(Decision.BLOCK, None, surface, tier, doc.version, th.tau_low, th.tau_high, True,
                               f"scorer_error:{type(exc).__name__}", (time.perf_counter() - t0) * 1e3)
        if not math.isfinite(logit):
            return RouteResult(Decision.BLOCK, None, surface, tier, doc.version, th.tau_low, th.tau_high, True,
                               "non_finite_score", (time.perf_counter() - t0) * 1e3)
        prob = sigmoid(logit / doc.temperature)
        dec = decide(prob, th.tau_low, th.tau_high)
        card = None
        if dec is Decision.REVIEW:
            card = {
                "surface": surface.value,
                "privilege_tier": tier.value,
                "calibrated_score": prob,
                "tau_low": th.tau_low,
                "tau_high": th.tau_high,
                "policy_version": doc.version,
            }
            if card_context is not None:
                try:
                    card.update(card_context())
                except Exception as exc:  # noqa: BLE001 - card enrichment must never flip a decision
                    card["card_context_error"] = type(exc).__name__
        return RouteResult(dec, prob, surface, tier, doc.version, th.tau_low, th.tau_high, False, "ok",
                           (time.perf_counter() - t0) * 1e3, card)
