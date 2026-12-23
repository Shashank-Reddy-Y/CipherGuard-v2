# HANDOFF — resume point (2026-12-23, end of Phase 8; branch `research/phase8` from `ce6f1ac`)

Read: this file, `CLAUDE.md`, `paper_evidence/CLAIMS_LEDGER.md`, `paper_evidence/LITERATURE_CHECK.md`,
`paper_evidence/PHASE7_FINDINGS.md`, `paper_evidence/PHASE6_FINDINGS.md`, `paper_evidence/BLOCKED_ITEMS.md`.
Next: **Phase 9** (`paper/main.tex`) — NOT started; wait for go-ahead (ideally after the Colab `_gpu_t4` files land).
Phase 1–7 notes: git history of this file.

## Environment
Main venv `CipherGuard/` (Py 3.11.9, torch 2.16 CPU, i5-1235U, 15.7 GB). AgentDojo in `.venv_agentdojo/`.
pytest: 139 passed. **GNU make is NOT installed on this machine**: the Makefile targets delegate to
`scripts/run_evidence.py`, so `python scripts/run_evidence.py {analysis,tables,figures,evidence}` == `make <target>`.

## Phase 8 — what exists
* `scripts/make_tables.py` → `paper_evidence/tables/table{1a..7d}_*.{csv,tex}` (23 tables) + `tables_manifest.json`
  (per-table source files, pending counts, git HEAD). Zero metric literals; every read printed as `[read] <path>`.
  Asserts: v2 per-transform recompute == Phase 4.5 CSV; v2.1 == Phase 6 CSV; homoglyph/zero-width v2.1 views
  byte-identical to v2 (stored logits reused).
* `scripts/make_figures.py` → `paper_evidence/figures/fig{1..6}_*.pdf` + 300-dpi PNG (Okabe-Ito, validated).
  Fig 3c recomputes ECE from preds and asserts equality with `temperature_ece_brier.csv`. PNGs visually checked.
* `scripts/evidence_common.py` (I/O + LaTeX helpers; tests in `tests/test_phase8_evidence.py`).
* `scripts/run_evidence.py`: re-runs `run_eval.py analyze` + `report_phase45.py` only when a `preds/*.jsonl` is newer
  than `summary_main.csv` (full 10k-bootstrap analysis), then tables/figures.
* `paper/references.bib` (32 entries; 28 verified, 3 corrected, 1 `[UNVERIFIED]` = Holm 1979) and
  `paper_evidence/LITERATURE_CHECK.md` (verification table + positioning matrix).
* `paper_evidence/CLAIMS_LEDGER.md`: 20 headline claims → raw file → table/fig, overclaim bans, Colab slot map.

## Pending Colab slots (16 table rows + Fig 4c panel; fill automatically on `run_evidence.py evidence`)
`preds/prompt_guard_2_{22m,86m}.jsonl`, `preds/judge_qwen2.5-{1.5b,3b}.jsonl` (T2a/b/c),
`downstream/downstream_qwen2.5-{3b,7b-4bit}_summary.json` (T5d), `attribution/pareto_piguard_gpu_t4_summary.csv`
(T5a, Fig 4c), `attribution/batching_audit_gpu_t4_summary.json` (T5c). New preds also change Holm corrections.

## Caveats to carry into Phase 9
* Literature corrections: "From Detection to Decision: Calibration and **Deferral**…" = arXiv:2610.20907 (preprint,
  not "Referral"); PISanitizer = arXiv:2511.10720 preprint (no EMNLP venue found); DecipherGuard cite as arXiv
  (comment says APSEC 2026, no DOI found); Presidio repo now redirects to `data-privacy-stack/presidio`.
* PHASE7_FINDINGS says 508 fuzz cases/run; `fuzz_report.json` says **488** (ledger §C).
* All Phase 6/7 caveats still apply (replay ≠ live rollout, confirmation-gate dependence, CPU-only timings,
  unpatched egress gaps, v2.1 not held-out on the obfuscated slice).
* `.tex` tables not compiled here (no LaTeX toolchain checked); they use booktabs + `\resizebox` + `table*` for wide ones.
