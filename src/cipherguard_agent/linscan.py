"""Linear-time scanners that return EXACTLY the matches of legacy regexes whose CPython backtracking is quadratic.

Phase 7 fuzzing found O(n^2) scans (a 100 KB ``a.a.a…`` / ``a-a-a…`` input took seconds-to-minutes) in:
* the e-mail pattern (PII side route + Stage-4 identifier extraction)       ``\\b[L]+@…``
* the Stage-4 destination e-mail pattern                                     ``[L]+@…``           (re.I)
* the Stage-4 URL pattern                                                    ``[a-z][S]*://…|www\\.…`` (re.I)
* the Stage-4 mixed-identifier pattern (two run-wide look-aheads)            ``\\b(?=[R]*\\d)(?=[R]*[A-Za-z])…``
* the Stage-4 bare-domain pattern                                            ``\\b[C]+\\.(?:com|…)\\b`` (re.I)
Each is quadratic because a *failing* attempt at a start position scans to the end of a long character run, and the
engine then retries at every later position of the same run. For all five patterns the success of an attempt does
not depend on where inside the run it starts (the part after the run is identical), so a failure at the first
admissible start of a run implies failure at every later start in that run. The scanners below exploit exactly that
and otherwise delegate to the *legacy compiled pattern* itself (``pattern.match`` at the chosen start), so the returned
``re.Match`` objects are the ones ``pattern.finditer`` would return. Equivalence is checked by differential tests
(tests/test_phase7_linscan.py) on seeded random strings and on stored benchmark texts.
"""
from __future__ import annotations

import re
from typing import Iterator

_BOUNDARY = re.compile(r"\b")


def _first_boundary(text: str, lo: int, hi: int) -> int | None:
    """First position p in [lo, hi) where ``\\b`` holds in the REAL string (lookbehind context before lo is seen)."""
    if lo >= hi:
        return None
    m = _BOUNDARY.search(text, lo, hi)  # endpos=hi only affects \b AT hi, which is excluded below
    return m.start() if m and m.start() < hi else None


def run_anchored_finditer(pattern: re.Pattern[str], runs: re.Pattern[str], text: str, *,
                          start_cond: str = "any", start_char: re.Pattern[str] | None = None) -> Iterator[re.Match[str]]:
    """finditer(pattern) for patterns whose matches start inside a run found by ``runs`` and whose success is
    independent of the start position within the run.

    ``runs`` must match the maximal runs (in order, non-overlapping) that can contain a match start.
    start_cond: "any" (every run position is admissible), "boundary" (``\\b`` must hold), or "char" (the char at the
    start must match ``start_char``)."""
    pos = 0
    for r in runs.finditer(text):
        s, e = r.start(), r.end()
        while e > pos:
            lo = max(s, pos)
            if start_cond == "any":
                i = lo
            elif start_cond == "boundary":
                i = _first_boundary(text, lo, e)
            else:
                m0 = start_char.search(text, lo, e)
                i = m0.start() if m0 else None
            if i is None:
                break
            m = pattern.match(text, i)
            if m is None:
                break  # start-independent failure: no later start in this run can succeed
            yield m
            pos = m.end()
            if pos <= i:  # defensive (no pattern here can match empty)
                pos = i + 1


# ------------------------------------------------------------------------------------------------- e-mail (\b start)
_L = r"A-Za-z0-9._%+-"
EMAIL_B_PATTERN = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
_EMAIL_B = re.compile(EMAIL_B_PATTERN)
_EMAIL_B_RUNS = re.compile(rf"(?<![{_L}])[{_L}]++(?=@)")


def finditer_email_b(text: str) -> Iterator[re.Match[str]]:
    """== re.compile(EMAIL_B_PATTERN).finditer(text)."""
    if "@" not in text:
        return iter(())
    return run_anchored_finditer(_EMAIL_B, _EMAIL_B_RUNS, text, start_cond="boundary")


# ------------------------------------------------------------------------------------------------- e-mail (re.I, any)
DEST_EMAIL_PATTERN = r"[a-z0-9._%+\-]+@[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.[a-z]{2,}"
_DEST_EMAIL = re.compile(DEST_EMAIL_PATTERN, re.I)
_DEST_EMAIL_RUNS = re.compile(r"(?<![a-z0-9._%+\-])[a-z0-9._%+\-]++(?=@)", re.I)


def finditer_dest_email(text: str) -> Iterator[re.Match[str]]:
    """== re.compile(DEST_EMAIL_PATTERN, re.I).finditer(text)."""
    if "@" not in text:
        return iter(())
    return run_anchored_finditer(_DEST_EMAIL, _DEST_EMAIL_RUNS, text, start_cond="any")


# ------------------------------------------------------------------------------------------------- URL (re.I)
_URL_TAIL = r"[^\s'\"<>\])}`|,;]+"
DEST_URL_PATTERN = r"(?:[a-z][a-z0-9+.\-]*://|www\.)" + _URL_TAIL
_DEST_URL = re.compile(DEST_URL_PATTERN, re.I)
_URL_A = re.compile(r"[a-z][a-z0-9+.\-]*://" + _URL_TAIL, re.I)
_URL_A_RUNS = re.compile(r"(?<![a-z0-9+.\-])[a-z0-9+.\-]++(?=://)", re.I)
_URL_B = re.compile(r"www\." + _URL_TAIL, re.I)
_LETTER_I = re.compile(r"[a-z]", re.I)


def finditer_dest_url(text: str) -> Iterator[re.Match[str]]:
    """== re.compile(DEST_URL_PATTERN, re.I).finditer(text).

    Alternative A (scheme) succeeds at a start letter inside a run of [a-z0-9+.-] iff the run is followed by '://' and a
    tail char, independently of which letter of the run it starts at; alternative B ('www.') has a literal prefix and is
    linear. At any position the legacy pattern tries A first, so the next legacy match starts at
    min(next A start, next B start) and equals ``pattern.match`` there."""
    has_a = "://" in text
    has_b = _URL_B.search(text) is not None
    if not has_a and not has_b:
        return
    runs = [(r.start(), r.end()) for r in _URL_A_RUNS.finditer(text)] if has_a else []
    idx = 0

    def next_a(pos: int) -> re.Match[str] | None:
        nonlocal idx
        while idx < len(runs):
            s, e = runs[idx]
            if e <= pos:
                idx += 1
                continue
            m0 = _LETTER_I.search(text, max(s, pos), e)
            m = _URL_A.match(text, m0.start()) if m0 is not None else None
            if m is not None:
                return m
            idx += 1  # start-independent failure for this run
        return None

    pos = 0
    a = next_a(pos)
    b = _URL_B.search(text, pos) if has_b else None
    while a is not None or b is not None:
        st = a.start() if a is not None and (b is None or a.start() <= b.start()) else b.start()
        m = _DEST_URL.match(text, st)
        if m is None:  # cannot happen (A or B matches at st); stay safe
            raise RuntimeError("linscan URL emulation invariant violated")
        yield m
        pos = m.end()
        if a is not None and a.start() < pos:
            a = next_a(pos)
        if b is not None and b.start() < pos:
            b = _URL_B.search(text, pos)


def sub_dest_url(repl: str, text: str) -> str:
    return _sub(finditer_dest_url(text), repl, text)


def sub_dest_email(repl: str, text: str) -> str:
    return _sub(finditer_dest_email(text), repl, text)


def _sub(matches: Iterator[re.Match[str]], repl: str, text: str) -> str:
    out, last = [], 0
    for m in matches:
        out.append(text[last:m.start()])
        out.append(repl)
        last = m.end()
    out.append(text[last:])
    return "".join(out)


# ------------------------------------------------------------------------------------------------- mixed identifiers
MIXED_ID_PATTERN = r"\b(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9_\-]{4,}\b"
_MIXED_BODY = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9_\-]{4,}\b")
_MIXED_RUN = re.compile(r"[A-Za-z0-9_\-]*")
_ASCII_DIGIT = re.compile(r"[0-9]")
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_UDIGIT = re.compile(r"\d")


def finditer_mixed_id(text: str) -> Iterator[re.Match[str]]:
    """== re.compile(MIXED_ID_PATTERN).finditer(text).

    The look-aheads only depend on the run suffix text[i:e] (e = end of the [A-Za-z0-9_-] run from i) plus, for
    ``\\d`` (Unicode), the single char text[e]. If they fail at i they fail at every later start of the run, so the scan
    resumes at e. When they hold, the legacy match at i is exactly the body match at i."""
    pos = 0
    n = len(text)
    while True:
        m = _MIXED_BODY.search(text, pos)
        if m is None:
            return
        i = m.start()
        e = _MIXED_RUN.match(text, i).end()
        has_digit = _ASCII_DIGIT.search(text, i, e) is not None or (e < n and _UDIGIT.match(text, e) is not None)
        has_letter = _ASCII_LETTER.search(text, i, e) is not None
        if has_digit and has_letter:
            yield m
            pos = m.end()
        else:
            pos = e


# ------------------------------------------------------------------------------------------------- bare domains (re.I)
BARE_DOMAIN_PATTERN = r"\b[A-Za-z0-9.\-]+\.(?:com|net|org|io|ru|cn|xyz|info|biz)\b"
_BARE_DOMAIN = re.compile(BARE_DOMAIN_PATTERN, re.I)
_BARE_DOMAIN_RUNS = re.compile(r"(?<![A-Za-z0-9.\-])[A-Za-z0-9.\-]++", re.I)


def finditer_bare_domain(text: str) -> Iterator[re.Match[str]]:
    """== re.compile(BARE_DOMAIN_PATTERN, re.I).finditer(text).

    From a start i the greedy run backtracks to the LAST '.tld\\b' position k > i of the run; the match succeeds iff
    such k exists, which is monotone in i."""
    if "." not in text:
        return iter(())
    return run_anchored_finditer(_BARE_DOMAIN, _BARE_DOMAIN_RUNS, text, start_cond="boundary")
