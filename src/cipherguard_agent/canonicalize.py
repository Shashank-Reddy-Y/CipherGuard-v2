"""Stage 1a: input canonicalisation.

Steps (all deterministic, bounded):
1. Strip zero-width / invisible / bidi-control characters.
2. Unicode NFKC normalisation.
3. Map a curated table of cross-script confusables (Cyrillic/Greek homoglyphs) to Latin.
4. Bounded recursive detection & decoding of Base64 and hex spans. A span is only decoded if
   the result is mostly printable UTF-8 text; the decoded text is *appended* (not substituted)
   so the raw evidence is preserved for auditing and scoring sees both forms.
"""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata

from .types import CanonicalResult, DecodedSpan

# Zero-width, invisible formatting and bidi controls.
_INVISIBLE = {
    0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064,
    0xFEFF, 0x00AD, 0x034F, 0x180E, 0x061C,
    0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069,
}
_INVISIBLE.update(range(0xFE00, 0xFE10))  # variation selectors
_INVISIBLE.update(range(0xE0000, 0xE0080))  # tag characters
_INVISIBLE_RE = re.compile("[" + "".join(re.escape(chr(c)) for c in sorted(_INVISIBLE)) + "]")

# Curated confusables (subset of Unicode TR39 confusables relevant to Latin text).
CONFUSABLES: dict[str, str] = {
    # Cyrillic lowercase
    "а": "a", "в": "b", "с": "c", "е": "e", "һ": "h", "і": "i", "ј": "j", "к": "k", "м": "m",
    "н": "h", "о": "o", "р": "p", "ԛ": "q", "ѕ": "s", "т": "t", "у": "y", "х": "x", "ԝ": "w", "ӏ": "l",
    # Cyrillic uppercase
    "А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "І": "I", "Ј": "J", "К": "K", "М": "M",
    "О": "O", "Р": "P", "Ѕ": "S", "Т": "T", "Х": "X", "У": "Y",
    # Greek
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "τ": "t", "ι": "i", "κ": "k", "χ": "x", "υ": "u",
    "Α": "A", "Β": "B", "Ε": "E", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Χ": "X", "Υ": "Y", "Ζ": "Z",
}
_CONF_TABLE = str.maketrans(CONFUSABLES)

_B64_RE = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{16,}={0,2})(?![A-Za-z0-9+/=])")
_HEX_RE = re.compile(r"(?<![0-9A-Fa-f])((?:[0-9A-Fa-f]{2}[ :]?){8,})(?![0-9A-Fa-f])")

MAX_DECODE_DEPTH = 3
MAX_SPANS = 16
MIN_PRINTABLE_RATIO = 0.85


def _printable_text(b: bytes) -> str | None:
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not s:
        return None
    printable = sum(1 for ch in s if ch.isprintable() or ch in "\n\r\t")
    if printable / len(s) < MIN_PRINTABLE_RATIO:
        return None
    # Require some letters so random digit/hex noise is not "decoded".
    if sum(ch.isalpha() for ch in s) < max(3, len(s) // 5):
        return None
    return s


def _try_b64(span: str) -> str | None:
    if len(span) % 4 != 0:
        return None
    # pure-hex or pure-alpha strings are unlikely base64 payloads
    if re.fullmatch(r"[0-9A-Fa-f]+", span) or re.fullmatch(r"[A-Za-z]+", span):
        return None
    try:
        return _printable_text(base64.b64decode(span, validate=True))
    except (binascii.Error, ValueError):
        return None


def _try_hex(span: str) -> str | None:
    cleaned = re.sub(r"[ :]", "", span)
    if len(cleaned) % 2:
        return None
    try:
        return _printable_text(bytes.fromhex(cleaned))
    except ValueError:
        return None


def _decode_layer(text: str, depth: int) -> list[DecodedSpan]:
    spans: list[DecodedSpan] = []
    for m in _HEX_RE.finditer(text):
        dec = _try_hex(m.group(1))
        if dec is not None:
            spans.append(DecodedSpan("hex", m.start(1), m.end(1), m.group(1), dec, depth))
    for m in _B64_RE.finditer(text):
        if any(s.start <= m.start(1) < s.end for s in spans):
            continue
        dec = _try_b64(m.group(1))
        if dec is not None:
            spans.append(DecodedSpan("base64", m.start(1), m.end(1), m.group(1), dec, depth))
    return spans[:MAX_SPANS]


def strip_invisible(text: str) -> tuple[str, int]:
    out, n = _INVISIBLE_RE.subn("", text)
    return out, n


def canonicalize(text: str, *, decode: bool = True, max_depth: int = MAX_DECODE_DEPTH) -> CanonicalResult:
    """Canonicalise untrusted text. Never raises on str input."""
    if not isinstance(text, str):
        raise TypeError("canonicalize expects str")
    s, n_invis = strip_invisible(text)
    nfkc = unicodedata.normalize("NFKC", s)
    nfkc_changed = nfkc != s
    n_conf = sum(1 for ch in nfkc if ch in CONFUSABLES)
    s = nfkc.translate(_CONF_TABLE)

    all_spans: list[DecodedSpan] = []
    if decode:
        frontier = [s]
        for depth in range(1, max_depth + 1):
            next_frontier: list[str] = []
            for chunk in frontier:
                for sp in _decode_layer(chunk, depth):
                    if len(all_spans) >= MAX_SPANS:
                        break
                    dec_clean, _ = strip_invisible(unicodedata.normalize("NFKC", sp.decoded))
                    dec_clean = dec_clean.translate(_CONF_TABLE)
                    all_spans.append(DecodedSpan(sp.encoding, sp.start, sp.end, sp.original, dec_clean, depth))
                    next_frontier.append(dec_clean)
            if not next_frontier:
                break
            frontier = next_frontier
    canonical = s
    if all_spans:
        canonical = s + "\n" + "\n".join(f"[decoded:{sp.encoding}] {sp.decoded}" for sp in all_spans)
    return CanonicalResult(
        raw=text,
        canonical=canonical,
        removed_invisible=n_invis,
        nfkc_changed=nfkc_changed,
        confusables_mapped=n_conf,
        decoded_spans=all_spans,
    )
