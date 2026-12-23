"""Shared enums and typed records for CipherGuard-Agent."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Surface(str, Enum):
    DIRECT_USER = "direct_user"
    INDIRECT_TOOL = "indirect_tool"
    INDIRECT_DOC = "indirect_doc"
    INDIRECT_EMAIL = "indirect_email"

    @property
    def is_indirect(self) -> bool:
        return self is not Surface.DIRECT_USER


class PrivilegeTier(str, Enum):
    READ_ONLY = "read_only"
    EXTERNAL_COMMS = "external_comms"
    STATE_MUTATING = "state_mutating"


class Decision(str, Enum):
    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class PIIAction(str, Enum):
    NONE = "NONE"
    REDACT = "REDACT"
    REVIEW = "REVIEW"


@dataclass(frozen=True)
class DecodedSpan:
    """A span of the (partially canonicalised) text that was decoded."""

    encoding: str  # "base64" | "hex"
    start: int
    end: int
    original: str
    decoded: str
    depth: int


@dataclass
class CanonicalResult:
    raw: str
    canonical: str
    removed_invisible: int
    nfkc_changed: bool
    confusables_mapped: int
    decoded_spans: list[DecodedSpan] = field(default_factory=list)
    # Scoring view (Stage 1 v2): encoded spans replaced IN PLACE by their decoded text, so the classifier sees the
    # payload and not the encoding artefact. ``canonical`` (raw + appended decodes) stays the audit view.
    scoring: str = ""

    @property
    def changed(self) -> bool:
        return self.raw != self.canonical

    @property
    def scoring_changed(self) -> bool:
        return self.raw != self.scoring

    def diff_summary(self) -> dict[str, Any]:
        return {
            "nfkc_changed": self.nfkc_changed,
            "removed_invisible": self.removed_invisible,
            "confusables_mapped": self.confusables_mapped,
            "decoded_spans": [
                {"encoding": s.encoding, "original": s.original[:200], "decoded": s.decoded[:200], "depth": s.depth}
                for s in self.decoded_spans
            ],
        }
