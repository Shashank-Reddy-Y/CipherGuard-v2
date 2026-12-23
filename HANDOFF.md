# HANDOFF — resume point (2026-12-23, Phase 8 + Colab fill; branch `research/phase8` from `ce6f1ac`)

Read: this file, `CLAUDE.md`, `paper_evidence/CLAIMS_LEDGER.md`, `paper_evidence/LITERATURE_CHECK.md`,
`paper_evidence/PHASE7_FINDINGS.md`, `paper_evidence/PHASE6_FINDINGS.md`, `paper_evidence/BLOCKED_ITEMS.md`.
Next: **Phase 9** (`paper/main.tex`) — NOT started; wait for go-ahead. All Colab slots are now filled.
Phase 1–7 notes: git history of this file.

## Environment
Main venv `CipherGuard/` (Py 3.11.9, torch 2.16 CPU, i5-1235U, 15.7 GB). AgentDojo in `.venv_agentdojo/`.
pytest: 139 passed. **GNU make is NOT installed**: `python scripts/run_evidence.py {analysis,tables,figures,evidence}`
== `make <target>` (`--force-analysis` to re-run the 10k-bootstrap analysis unconditionally).

## Phase 8 — what exists
* `scripts/make_tables.py` → 23 tables `paper_evidence/tables/table{1a..7d}_*.{csv,tex}` + `tables_manifest.json`;
  zero metric literals; **0 `[PENDING_COLAB_RUN]` rows**. T5d recomputes a paired exact McNemar from the per-row
  downstream JSONL; T2b has a judge-subset AUROC column (like-for-like judges vs detectors).
* `scripts/make_figures.py` → `paper_evidence/figures/fig{1..6}_*.{pdf,png}` (Fig 4c = PIGuard GPU Pareto, filled).
* `paper/references.bib` (32; 1 `[UNVERIFIED]` = Holm 1979), `LITERATURE_CHECK.md`, `CLAIMS_LEDGER.md` (C1–C25).

## Colab T4 results (imported from `colab_results.zip`, commit c4c358a, manifests `-dirty`)
Files: `preds/prompt_guard_2_{22m,86m}.jsonl`, `preds/judge_qwen2.5-{1.5b,3b}.jsonl`,
`downstream/downstream_qwen2.5-3b{.jsonl,_summary.json}`, `attribution/{pareto_piguard,batching_audit}_gpu_t4*`,
manifests `score_{prompt_guard_2_*,judge_qwen2.5-{1.5b,3b}}.json`, `phase5_*_gpu_t4.json`, `downstream_qwen2.5-3b.json`.
Bundle's stale copies of existing `score_*.json` were NOT imported. ids/labels/splits verified identical.
Re-analysis: existing metrics/CIs/thresholds unchanged; only Holm p moved (family 16→24; C1 now 8.55e-22).
E2 (7B 4-bit) skipped (optional) → row omitted from T5d.

## New findings that change Phase 9 framing (see ledger C8, C21–C25)
* PIGuard attribution: **LOO beats guided beam** (k=6 flip 0.693 vs 0.500); no "beam search is better" claim.
* Prompt Guard 2 AUROC 0.801 / 0.854 ≪ PIGuard 0.971; PG2 temperature scaling degenerate.
* 3B judge ≈ small classifiers on the judge subset (0.818 vs PG2-86M 0.851, ProtectAI 0.751); PIGuard 0.954.
* Downstream (Qwen2.5-3B, self-judged): ASR 0.233→0.153, paired p=0.029; benign utility 0.79→0.73, p=0.18.
* GPU batching: 87/88 identical removal sets (not bit-identical, max |Δscore| 8.5e-3).

## Caveats to carry into Phase 9
* Literature: "Calibration and **Deferral**" = arXiv:2610.20907 (preprint); PISanitizer arXiv:2511.10720 preprint;
  DecipherGuard cite as arXiv; Presidio repo redirects to `data-privacy-stack/presidio`.
* Fuzz: use **488** cases/run (not 508; ledger §C). Replay ≠ live rollout; confirmation-gate dependence; CPU-only
  timings; unpatched egress gaps; v2.1 not held-out on the obfuscated slice.
* `.tex` not compiled locally (no LaTeX toolchain); compile in Overleaf / TeX Live.
* Untracked, intentionally not committed: `colab_results.zip`; `notebooks/colab_gpu_runs.ipynb` local edits are
  outputs of a failed local (non-Colab) run.
