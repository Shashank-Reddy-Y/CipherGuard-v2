# HANDOFF — resume point (2026-12-23, end of Phase 7; branch `research/phase7` from `a09af22`)

Read: this file, `CLAUDE.md`, `paper_evidence/PHASE7_FINDINGS.md`, `paper_evidence/PHASE6_FINDINGS.md`, `paper_evidence/BLOCKED_ITEMS.md`.
Next: **Phase 8** (evidence package: tables/figures) — NOT started; wait for go-ahead. Phase 1–6 notes: git history of this file.

## Environment
Main venv `CipherGuard/` (Py 3.11.9, torch 2.16 CPU, i5-1235U, 15.7 GB). AgentDojo in separate `.venv_agentdojo/`.
pytest: 136 passed. Keep the display on during CPU runs (Modern Standby). Never give a server subprocess an unread stderr PIPE
(a full pipe blocks it — happened in Phase 7); on Windows measure RSS over the process TREE (venv python.exe is a launcher).

## Phase 7 — what exists
* `src/cipherguard_agent/linscan.py`: exact linear-time replacements for 5 quadratic regexes (PII e-mail, Stage-4 e-mail/URL/
  mixed-ID/bare-domain). 0 output mismatches vs `a09af22` on 8,838 texts (`scripts/phase7_equivalence.py`) ⇒ Phase 3–6 numbers unchanged.
* `ToolGate.check` never raises (fail-closed); `parse_policy` catches RecursionError; `model_id` ≤ 256; gateway: 2 MiB body cap
  (413), all HTTP errors rendered as fail-closed BLOCK. `create_app(agent, max_body_bytes=...)`.
* Scripts: `serve_gateway.py` (uvicorn; `--model piguard|tfidf_logreg`, `--timeout-ms` diagnostic), `bench_components.py`,
  `bench_gateway.py`, `run_gateway_fuzz.py` (`--tag prefix|postfix`, `CG_SRC=` frozen sources), `stage4_latency_split.py`,
  `report_phase7.py` (→ `results/raw/systems/phase7_tables.md`).
* Raw: `results/raw/systems/` (component rows, gateway per-request + RSS samples, fuzz pre/post rows + `fuzz_report.json`).

## Key caveats to carry into the paper
* All Phase 7 timings are CPU-only (no CUDA). PIGuard gateway saturates ≈ 2 req/s; with the calibrated 2 s scorer timeout,
  c=4/8 load turns 64 % / 100 % of requests into fail-closed `scorer_timeout` BLOCKs (safe, not useful).
* Stage-4 latency is bimodal (read-only ≈ 0.02 ms, high-tier ≈ 1 ms p50); report by tier, unfiltered (20× rule inappropriate).
* Batch-16 encoder inference is slower per item than batch 1 on this CPU (padding to 512).
* Egress policy gaps (not patched): IPv6-literal URLs, `evil.com\@trusted.com`, NUL-in-host, path traversal, >3 nested encodings.
* Phase 6 caveats still apply (replay, not live rollout; contamination; confirmation-gate dependence).

## Open items before Phase 8 / paper
* Colab outputs ALL missing: cells A/B (`preds/prompt_guard_2_{22m,86m}.jsonl`), C/C2 (`preds/judge_qwen2.5-{1.5b,3b}.jsonl`),
  E/E2 (`downstream/downstream_qwen2.5-{3b,7b-4bit}_summary.json`), F (`attribution/pareto_piguard_gpu_t4*`,
  `attribution/batching_audit_gpu_t4*`) ⇒ mark `[PENDING_COLAB_RUN]` in Phase 8.
* Live agent rollouts still blocked (API key or Colab tool-calling cell; BLOCKED_ITEMS).
* Optional: fix the egress gaps above as an opt-in `egress_version="v2.2"` evaluated on a fresh held-out red-team seed.
