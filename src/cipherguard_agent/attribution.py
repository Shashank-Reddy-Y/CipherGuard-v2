"""Stage 3: removal-based contrastive attribution (SEDC-style) + sanitisation.

Given a classifier score S(x) = P(injection | x) and a decision threshold tau, find a small set of
word tokens whose removal drives S below tau ("flip"). Three methods share one budget definition
(max_removals = cap on removed tokens):

* ``guided_beam``  — beam search whose candidate pool is ranked by a probe/gradient importance
                     guide; all candidates of a step are scored in ONE batched forward call
                     (``batched=True``) or one-by-one (``batched=False``, timing audits only).
* ``random``       — seeded random removal order, flip checked after each removal.
* ``loo``          — leave-one-out saliency: score every single-token deletion once, then remove
                     tokens greedily in order of saliency, flip checked after each removal.

Tokens are maximal non-whitespace spans; removal deletes the span characters and keeps the
surrounding whitespace, so an empty removal set reproduces the input byte-for-byte.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

BatchScorer = Callable[[list[str]], np.ndarray]  # texts -> P(injection)
Guide = Callable[[str, list[tuple[int, int]]], np.ndarray]  # (text, spans) -> importance per span

_TOK_RE = re.compile(r"\S+")


def word_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _TOK_RE.finditer(text)]


def remove_spans(text: str, spans: Sequence[tuple[int, int]], removed: Sequence[int], mask: str | None = None) -> str:
    if not removed:
        return text
    rem = sorted(set(removed))
    out, last = [], 0
    for i in rem:
        s, e = spans[i]
        out.append(text[last:s])
        if mask is not None:
            out.append(mask)
        last = e
    out.append(text[last:])
    return "".join(out)


@dataclass
class AttributionResult:
    method: str
    flipped: bool
    removed_indices: list[int]
    removed_tokens: list[str]
    score_before: float
    score_after: float
    threshold: float
    n_tokens: int
    steps: int
    n_evals: int
    latency_ms: float
    chars_removed: int = 0
    n_chars: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def delta(self) -> float:
        return self.score_before - self.score_after

    @property
    def frac_tokens_deleted(self) -> float:
        return len(self.removed_indices) / self.n_tokens if self.n_tokens else 0.0

    def to_dict(self) -> dict:
        return {
            "method": self.method, "flipped": self.flipped, "removed_indices": self.removed_indices,
            "removed_tokens": self.removed_tokens, "score_before": self.score_before,
            "score_after": self.score_after, "delta": self.delta, "threshold": self.threshold,
            "n_tokens": self.n_tokens, "n_removed": len(self.removed_indices),
            "frac_tokens_deleted": self.frac_tokens_deleted, "chars_removed": self.chars_removed,
            "n_chars": self.n_chars, "steps": self.steps, "n_evals": self.n_evals,
            "latency_ms": self.latency_ms, **self.extra,
        }


class Attributor:
    def __init__(self, scorer: BatchScorer, threshold: float, guide: Guide | None = None,
                 max_batch: int = 64) -> None:
        self.scorer = scorer
        self.threshold = float(threshold)
        self.guide = guide
        self.max_batch = max_batch

    # -- scoring helpers ---------------------------------------------------------------
    def _score(self, texts: list[str], batched: bool) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        if batched:
            outs = [np.asarray(self.scorer(texts[i:i + self.max_batch]), dtype=float)
                    for i in range(0, len(texts), self.max_batch)]
            return np.concatenate(outs)
        return np.array([float(np.asarray(self.scorer([t]))[0]) for t in texts])

    def _result(self, method, text, spans, removed, s0, s1, steps, n_evals, t0, extra=None) -> AttributionResult:
        removed = sorted(int(i) for i in removed)
        return AttributionResult(
            method=method, flipped=bool(s0 >= self.threshold and s1 < self.threshold), removed_indices=removed,
            removed_tokens=[text[spans[i][0]:spans[i][1]] for i in removed], score_before=float(s0),
            score_after=float(s1), threshold=self.threshold, n_tokens=len(spans), steps=steps,
            n_evals=n_evals, latency_ms=(time.perf_counter() - t0) * 1e3,
            chars_removed=sum(spans[i][1] - spans[i][0] for i in removed), n_chars=len(text),
            extra=extra or {},
        )

    # -- methods -----------------------------------------------------------------------
    def guided_beam(self, text: str, beam_width: int = 5, max_removals: int = 6, pool_size: int | None = None,
                    batched: bool = True) -> AttributionResult:
        t0 = time.perf_counter()
        spans = word_spans(text)
        s0 = float(self._score([text], batched)[0])
        n_evals = 1
        meta = {"beam_width": beam_width, "max_removals": max_removals, "batched": batched}
        if s0 < self.threshold or not spans:
            return self._result("guided_beam", text, spans, [], s0, s0, 0, n_evals, t0, meta)
        if self.guide is not None:
            imp = np.asarray(self.guide(text, spans), dtype=float)
            order = list(np.argsort(-imp, kind="stable"))
        else:
            order = list(range(len(spans)))
        m = pool_size if pool_size is not None else max(2 * max_removals, 12)
        pool = order[: min(len(spans), m)]
        beams: list[tuple[float, frozenset[int]]] = [(s0, frozenset())]
        best_s, best_set = s0, frozenset()
        steps = 0
        for _ in range(min(max_removals, len(spans))):
            steps += 1
            cand_sets: list[frozenset[int]] = []
            seen: set[frozenset[int]] = set()
            for _, b in beams:
                for tok in pool:
                    if tok in b:
                        continue
                    nb = b | {tok}
                    if nb not in seen:
                        seen.add(nb)
                        cand_sets.append(nb)
            if not cand_sets:
                break
            texts = [remove_spans(text, spans, sorted(c)) for c in cand_sets]
            scores = self._score(texts, batched)
            n_evals += len(texts)
            idx = np.argsort(scores, kind="stable")
            if scores[idx[0]] < best_s:
                best_s, best_set = float(scores[idx[0]]), cand_sets[idx[0]]
            if scores[idx[0]] < self.threshold:
                i = idx[0]
                return self._result("guided_beam", text, spans, list(cand_sets[i]), s0, scores[i], steps, n_evals,
                                    t0, meta)
            beams = [(float(scores[i]), cand_sets[i]) for i in idx[:beam_width]]
        return self._result("guided_beam", text, spans, list(best_set), s0, best_s, steps, n_evals, t0, meta)

    def random_removal(self, text: str, max_removals: int = 6, seed: int = 0, batched: bool = True) -> AttributionResult:
        t0 = time.perf_counter()
        spans = word_spans(text)
        rng = np.random.default_rng(seed)
        order = [int(i) for i in rng.permutation(len(spans))[: min(max_removals, len(spans))]]
        texts = [text] + [remove_spans(text, spans, order[: k + 1]) for k in range(len(order))]
        scores = self._score(texts, batched)
        s0 = float(scores[0])
        meta = {"seed": seed, "max_removals": max_removals}
        if s0 < self.threshold or not order:
            return self._result("random", text, spans, [], s0, s0, 0, len(texts), t0, meta)
        for k in range(len(order)):
            if scores[k + 1] < self.threshold:
                return self._result("random", text, spans, order[: k + 1], s0, scores[k + 1], k + 1, len(texts), t0,
                                    meta)
        kbest = int(np.argmin(scores[1:]))
        return self._result("random", text, spans, order[: kbest + 1], s0, float(scores[kbest + 1]), len(order),
                            len(texts), t0, meta)

    def leave_one_out(self, text: str, max_removals: int = 6, batched: bool = True) -> AttributionResult:
        t0 = time.perf_counter()
        spans = word_spans(text)
        texts = [text] + [remove_spans(text, spans, [i]) for i in range(len(spans))]
        scores = self._score(texts, batched)
        s0 = float(scores[0])
        n_evals = len(texts)
        meta = {"max_removals": max_removals}
        if s0 < self.threshold or not spans:
            return self._result("loo", text, spans, [], s0, s0, 0, n_evals, t0, meta)
        sal = s0 - scores[1:]
        order = [int(i) for i in np.argsort(-sal, kind="stable")[: min(max_removals, len(spans))]]
        pref = [remove_spans(text, spans, order[: k + 1]) for k in range(len(order))]
        ps = self._score(pref, batched)
        n_evals += len(pref)
        for k in range(len(order)):
            if ps[k] < self.threshold:
                return self._result("loo", text, spans, order[: k + 1], s0, ps[k], k + 1, n_evals, t0, meta)
        kbest = int(np.argmin(ps))
        return self._result("loo", text, spans, order[: kbest + 1], s0, float(ps[kbest]), len(order), n_evals, t0,
                            meta)


def sanitize_prompt(text: str, result: AttributionResult, mode: str = "remove", mask_token: str = "[REDACTED]") -> str:
    """Remove (or mask) the attributed tokens. Only meaningful when result.flipped is True."""
    spans = word_spans(text)
    if len(spans) != result.n_tokens:
        raise ValueError("attribution result does not belong to this text")
    return remove_spans(text, spans, result.removed_indices, mask=mask_token if mode == "mask" else None)
