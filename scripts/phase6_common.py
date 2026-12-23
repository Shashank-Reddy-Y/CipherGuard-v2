"""Shared helpers for Phase 6 scripts (agent benchmark + adaptive red-team).

* ``Scorer``: PIGuard (local re-implementation, pinned revision, same windowing as Phases 3-5) with an on-disk,
  sha1-keyed score cache so every logit used in a table is persisted in ``results/raw/``.
  For each text it stores ``logit_raw`` (raw PIGuard) and ``logit_cg_<ver>`` (PIGuard on the Stage-1 scoring view).
* Thresholds are read from ``results/raw/metrics/calibration.json`` (Phase 4; never re-fit here).
* ``boot_ci``: percentile bootstrap CI of a mean of 0/1 outcomes (iid resampling, fixed seed).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cipherguard_agent.canonicalize import canonicalize  # noqa: E402

SEED = 13
PIGUARD_REPO = "leolee99/PIGuard"
PIGUARD_REV = "dd78b24e330193a22d2293ac66922dd4f982f563"


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def thresholds() -> dict:
    cal = json.loads((ROOT / "results" / "raw" / "metrics" / "calibration.json").read_text(encoding="utf-8"))
    cg, pg = cal["systems"]["cipherguard[piguard]"], cal["systems"]["piguard"]
    return {
        "cg_macro_f1": cg["macro_f1_thresholds"]["indirect"]["t"],  # headline 'dual' regime, indirect surface
        "cg_cal1pct": cg["fpr_thresholds"]["1pct"]["t"],
        "piguard_macro_f1": pg["macro_f1_thresholds"]["global"]["t"],  # headline 'global' regime
        "piguard_cal1pct": pg["fpr_thresholds"]["1pct"]["t"],
        "source": "results/raw/metrics/calibration.json",
    }


class Scorer:
    def __init__(self, cache_path: Path, threads: int | None = None, decoders: tuple[str, ...] = ("v2",)) -> None:
        self.cache_path = Path(cache_path)
        self.cache: dict[str, dict] = {}
        self.decoders = decoders
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.cache[r["sha1"]] = r
        self._clf = None
        self.threads = threads
        self.load_report: dict = {}
        self.n_model_texts = 0
        self.model_seconds = 0.0

    def _model(self):
        if self._clf is None:
            from cipherguard_agent.classifiers.hf import HFClassifier
            from cipherguard_agent.classifiers.piguard_local import load_piguard_local

            mdl, tok, rep = load_piguard_local(PIGUARD_REV)
            self._clf = HFClassifier(PIGUARD_REPO, PIGUARD_REV, model=mdl, tokenizer=tok, name="piguard",
                                     num_threads=self.threads)
            self.load_report = {**rep, "max_length": self._clf.max_length, "stride": self._clf.stride,
                                "batch_size": self._clf.batch_size}
        return self._clf

    def _logits(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        t0 = time.perf_counter()
        out = [float(x) for x in self._model().predict_logits(texts)]
        self.model_seconds += time.perf_counter() - t0
        self.n_model_texts += len(texts)
        return out

    def score(self, texts: list[str], chunk: int = 64) -> dict[str, dict]:
        """Return {sha1: record}; computes only what is missing from the cache, appending to it."""
        need = {}
        for t in texts:
            h = sha1(t)
            rec = self.cache.get(h)
            if rec is None or any(f"logit_cg_{d}" not in rec for d in self.decoders):
                need[h] = t
        if need:
            items = sorted(need.items())
            with self.cache_path.open("a", encoding="utf-8") as fh:
                for b in range(0, len(items), chunk):
                    part = items[b:b + chunk]
                    recs = {h: dict(self.cache.get(h, {"sha1": h, "n_chars": len(t)})) for h, t in part}
                    todo_raw = [(h, t) for h, t in part if "logit_raw" not in recs[h]]
                    for (h, _), z in zip(todo_raw, self._logits([t for _, t in todo_raw])):
                        recs[h]["logit_raw"] = z
                    for d in self.decoders:
                        key = f"logit_cg_{d}"
                        views = {h: canonicalize(t, decoder=d).scoring for h, t in part if key not in recs[h]}
                        changed = {h: v for h, v in views.items() if v != need[h]}
                        for h in views:
                            recs[h][f"canon_changed_{d}"] = h in changed
                            if h not in changed:
                                recs[h][key] = recs[h]["logit_raw"]
                        ch_items = sorted(changed.items())
                        for (h, _), z in zip(ch_items, self._logits([v for _, v in ch_items])):
                            recs[h][key] = z
                    for h, r in recs.items():
                        self.cache[h] = r
                        fh.write(json.dumps(r) + "\n")
                    print(f"  scored {min(b + chunk, len(items))}/{len(items)} new texts "
                          f"({self.model_seconds:.0f}s model time)", flush=True)
        return {sha1(t): self.cache[sha1(t)] for t in texts}


def boot_ci(x, n_boot: int = 2000, seed: int = SEED, alpha: float = 0.05) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def write_manifest(tag: str, extra: dict) -> None:
    import write_manifest as wm  # scripts/write_manifest.py

    from cipherguard_agent import _compat

    extra = {**extra, "applied_shims": list(getattr(_compat, "applied_shims", []))}
    wm.write(tag, SEED, " ".join([Path(sys.executable).name] + sys.argv), extra)
