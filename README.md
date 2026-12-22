# CipherGuard-Agent

Research code for a defensive prompt-injection guardrail for LLM agents:
canonicalisation → calibrated, privilege-tiered three-way router (ALLOW / REVIEW / BLOCK) →
batched removal-based attribution & sanitisation → deterministic tool-action gate.

**Status:** Phases 0–2 complete (data assembled, library + 68 passing tests). No experimental results yet.
See `HANDOFF.md` for the current state and next steps.

```
src/cipherguard_agent/   canonicalize, pii, policy, router, calibration, attribution, toolgate,
                         pipeline, gateway (FastAPI), metrics, classifiers/{lexical,hf,judge}
scripts/                 download_data.py, prepare_data.py, write_manifest.py
configs/                 policy + tool registry examples
tests/                   pytest suite (make test)
paper_evidence/          postmortem, dataset manifest & contamination audit, blocked items
data/splits/             locked split IDs (raw data in data/pinned/, gitignored)
```

Quick start (Windows, venv at `CipherGuard/`):
```
make setup   # install requirements + editable package
make data    # clone/pin benchmarks, download HF sets, build splits
make test
```

Integrity rule: every reported number must trace to a file in `results/raw/`.
