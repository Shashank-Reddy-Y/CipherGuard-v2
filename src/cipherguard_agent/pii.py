"""Stage 1b: PII detection as an *independent* route.

The PII route produces its own action (NONE / REDACT / REVIEW). It never contributes to the
prompt-injection risk score: there is deliberately no function in this package that combines a
PII score with an injection probability (see scripts/legacy_presidio_max.py for the failure mode).
An optional Microsoft Presidio adapter is provided if `presidio_analyzer` is installed.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .linscan import EMAIL_B_PATTERN, finditer_email_b
from .types import PIIAction

_PATTERNS: dict[str, re.Pattern[str]] = {
    "EMAIL": re.compile(EMAIL_B_PATTERN),  # scanned with linscan.finditer_email_b (same matches, linear time)
    "US_SSN": re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    "PHONE": re.compile(r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)"),
    "IP_ADDRESS": re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
}
_HIGH_RISK = {"US_SSN", "CREDIT_CARD", "IBAN"}


def _luhn_ok(digits: str) -> bool:
    ds = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(ds) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(ds)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


@dataclass(frozen=True)
class PIIEntity:
    kind: str
    start: int
    end: int
    text: str


@dataclass
class PIIResult:
    entities: list[PIIEntity] = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return bool(self.entities)

    @property
    def action(self) -> PIIAction:
        if not self.entities:
            return PIIAction.NONE
        if any(e.kind in _HIGH_RISK for e in self.entities):
            return PIIAction.REVIEW
        return PIIAction.REDACT


class RegexPIIDetector:
    name = "regex_pii_v1"

    def detect(self, text: str) -> PIIResult:
        ents: list[PIIEntity] = []
        for kind, pat in _PATTERNS.items():
            for m in (finditer_email_b(text) if kind == "EMAIL" else pat.finditer(text)):
                if kind == "CREDIT_CARD" and not _luhn_ok(m.group(0)):
                    continue
                ents.append(PIIEntity(kind, m.start(), m.end(), m.group(0)))
        ents.sort(key=lambda e: (e.start, e.end))
        return PIIResult(ents)


class PresidioPIIDetector:  # pragma: no cover - optional dependency
    name = "presidio"

    def __init__(self) -> None:
        from presidio_analyzer import AnalyzerEngine  # type: ignore

        self._engine = AnalyzerEngine()

    def detect(self, text: str) -> PIIResult:
        res = self._engine.analyze(text=text, language="en")
        return PIIResult([PIIEntity(r.entity_type, r.start, r.end, text[r.start:r.end]) for r in res])


def redact(text: str, result: PIIResult) -> str:
    out, last = [], 0
    for e in result.entities:
        if e.start < last:
            continue
        out.append(text[last:e.start])
        out.append(f"<{e.kind}>")
        last = e.end
    out.append(text[last:])
    return "".join(out)
