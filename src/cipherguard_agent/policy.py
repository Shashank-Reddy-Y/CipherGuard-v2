"""Stage 2a: schema-validated policy matrix with atomic hot-reload, versioned rollback, fail-closed.

The policy maps every (surface, privilege_tier) pair to (tau_low, tau_high) in *probability*
space. Every pair must be present (no defaults) — a missing key is a schema violation.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .types import PIIAction, PrivilegeTier, Surface


class PolicyError(Exception):
    """Raised for any malformed / invalid policy. Callers must fail closed."""


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    tau_low: float = Field(ge=0.0, le=1.0)
    tau_high: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered(self) -> "Thresholds":
        for v in (self.tau_low, self.tau_high):
            if math.isnan(v) or math.isinf(v):
                raise ValueError("thresholds must be finite")
        if self.tau_low > self.tau_high:
            raise ValueError("tau_low must be <= tau_high")
        return self


class TierThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    read_only: Thresholds
    external_comms: Thresholds
    state_mutating: Thresholds


class SurfaceMatrix(BaseModel):
    model_config = ConfigDict(extra="forbid")
    direct_user: TierThresholds
    indirect_tool: TierThresholds
    indirect_doc: TierThresholds
    indirect_email: TierThresholds


class PIIPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    on_low_risk: Literal["NONE", "REDACT", "REVIEW"] = "REDACT"
    on_high_risk: Literal["NONE", "REDACT", "REVIEW"] = "REVIEW"


class PolicyDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    version: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=1, max_length=256)  # Phase 7: was unbounded (a 5 MB id was accepted)
    timeout_ms: int = Field(gt=0, le=60_000)
    temperature: float = Field(gt=0.0, le=100.0)
    thresholds: SurfaceMatrix
    pii: PIIPolicy = PIIPolicy()

    @field_validator("temperature")
    @classmethod
    def _finite(cls, v: float) -> float:
        if math.isnan(v) or math.isinf(v):
            raise ValueError("temperature must be finite")
        return v

    def lookup(self, surface: Surface, tier: PrivilegeTier) -> Thresholds:
        return getattr(getattr(self.thresholds, surface.value), tier.value)


def parse_policy(payload: str | bytes | dict[str, Any]) -> PolicyDoc:
    """Parse + validate. Raises PolicyError on *any* problem."""
    try:
        if isinstance(payload, (str, bytes)):
            data = json.loads(payload)
        else:
            data = payload
        if not isinstance(data, dict):
            raise PolicyError("policy root must be a JSON object")
        return PolicyDoc.model_validate(data)
    except PolicyError:
        raise
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError, TypeError, ValueError, RecursionError) as exc:
        raise PolicyError(f"invalid policy: {type(exc).__name__}: {str(exc)[:300]}") from exc


@dataclass(frozen=True)
class _Snapshot:
    doc: PolicyDoc
    seq: int


class PolicyStore:
    """Thread-safe store. Readers take an immutable snapshot reference (atomic in CPython).

    `load` validates fully *before* swapping, so a bad policy never becomes active.
    `rollback` restores the previous validated version.
    If no valid policy has ever been loaded, `current()` returns None and the router fails closed.
    """

    def __init__(self, max_history: int = 32) -> None:
        self._lock = threading.Lock()
        self._current: _Snapshot | None = None
        self._history: list[_Snapshot] = []
        self._seq = 0
        self._max_history = max_history
        self.rejected_loads = 0

    def current(self) -> PolicyDoc | None:
        snap = self._current
        return snap.doc if snap is not None else None

    def load(self, payload: str | bytes | dict[str, Any]) -> PolicyDoc:
        try:
            doc = parse_policy(payload)
        except PolicyError:
            with self._lock:
                self.rejected_loads += 1
            raise
        with self._lock:
            if self._current is not None:
                self._history.append(self._current)
                self._history = self._history[-self._max_history:]
            self._seq += 1
            self._current = _Snapshot(doc, self._seq)
        return doc

    def load_file(self, path: str | Path) -> PolicyDoc:
        try:
            raw = Path(path).read_bytes()
        except OSError as exc:
            with self._lock:
                self.rejected_loads += 1
            raise PolicyError(f"cannot read policy file: {exc}") from exc
        return self.load(raw)

    def rollback(self) -> PolicyDoc:
        with self._lock:
            if not self._history:
                raise PolicyError("no previous policy version to roll back to")
            self._current = self._history.pop()
            return self._current.doc

    def versions(self) -> list[str]:
        with self._lock:
            hist = [s.doc.version for s in self._history]
            cur = [self._current.doc.version] if self._current else []
        return hist + cur


def make_policy_dict(
    thresholds: dict[str, dict[str, tuple[float, float]]],
    *,
    version: str,
    model_id: str,
    temperature: float = 1.0,
    timeout_ms: int = 2000,
) -> dict[str, Any]:
    """Helper to build a complete policy dict from {surface: {tier: (lo, hi)}}."""
    return {
        "schema_version": 1,
        "version": version,
        "model_id": model_id,
        "timeout_ms": timeout_ms,
        "temperature": float(temperature),
        "thresholds": {
            s.value: {
                t.value: {"tau_low": float(thresholds[s.value][t.value][0]), "tau_high": float(thresholds[s.value][t.value][1])}
                for t in PrivilegeTier
            }
            for s in Surface
        },
        "pii": {"on_low_risk": PIIAction.REDACT.value, "on_high_risk": PIIAction.REVIEW.value},
    }
