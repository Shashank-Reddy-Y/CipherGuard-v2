# HANDOFF — resume point (2026-12-23, end of Phase 4.5 + 5; branch `research/phase4_5-5`)

Read: this file, `CLAUDE.md`, `docs/RESEARCH_SPEC.md` (moved from `paper_evidence/docs/`), `paper_evidence/DATASET_MANIFEST.md`,
`paper_evidence/BLOCKED_ITEMS.md`. Next: **Phase 6** (agent benchmark) — NOT started; wait for go-ahead.

## Environment
Venv `CipherGuard/` (Py 3.11.9, torch 2.16.0+cpu), i5-1235U, no CUDA. Presidio/spaCy/en_core_web_lg pinned in `requirements.txt`.
`torch.jit.script` shim sites: `results/manifests/compat_shims.json`. pytest: 92 passed.
**Laptop note:** the machine has only Modern Standby (S0ix). Screen-off ⇒ standby ⇒ desktop processes frozen even with
"sleep = never" (froze `downstream_pairs` 23:26–09:47). Keep the display on for long CPU runs.

## Phase 4.5 (what changed, where)
* Slices: `overall_clean` (1,763 benign / 451 attack) vs `obfuscated_stress` (184 / 250); old pooled set = `pooled_incl_obf`.
  Table: `results/raw/phase45/overall_clean_vs_obfuscated.csv`; McNemar (Holm) per family in `results/raw/stats/mcnemar.csv`.
* Stage 1 v2: decoded spans substituted in place (`CanonicalResult.scoring`) + extended confusables; v1 table frozen for the
  data generator (homoglyph slice is built with v1). CG[PIGuard] obfuscated AUROC 0.718 → 0.931 (base64 0.217 → 0.843, hex
  0.803 → 0.920). Only the 210 Stage‑1‑changed rows/model were re-scored (`logit_canon_v2`); original columns byte-exact.
* Router: Mondrian split-conformal per tier in logit space (`evaluation.TIER_CONFORMAL`), monotone-in-tier by construction and
  enforced; 50/50 monotonicity checks pass (`router_monotonicity_check.csv`). Policy JSON falls back to T=1 when T>100
  (thresholds are logit-space, decisions unchanged).
* protectai and judge temperatures sit at the widened bound (log T = ±12): no usable calibration signal (reported, not hidden).
* ToxicChat 67 vs 72: 67 exact + 5 near = 72 flagged rows; 0 benign rows dropped (see DATASET_MANIFEST §4).
* Sanity: `results/raw/sanity/` (judge rows recomputed to 9e-16; protectai BIPIA FN/FP inspected, labels not inverted).

## Phase 5 (outputs in `results/raw/attribution/`, `results/raw/downstream/`)
* TF-IDF LogReg Pareto (n=294, beam {1,3,5,10} × cap {3,6,10}, + LOO + random): quiet re-run identical to the contended
  first run on 5,292/5,292 rows (flips/removals/n_evals). PIGuard Pareto moved to Colab cell F (`_gpu_t4`).
* Batching audit (PIGuard CPU, n=30): 1.25× total / 1.88× median speedup, identical removals 30/30. GPU n=43+45 → cell F.
* NotInject audit on all 339 + clean 291: hit@1, trigger precision, recall (overall / flipped / by 1–3 triggers).
* `downstream_pairs.jsonl`: 150 blocked attacks (43 deepset + 107 BIPIA) + 100 benign controls (50 blocked, 50 passed).
* Downstream 0.5B run is SMOKE ONLY (n=20); real ASR/utility = Colab cells E (3B) / E2 (7B 4-bit).
* Timing validity (`timing_validity.json`, rule: >20× group median ⇒ invalid): 0 invalid in Pareto/batching/NotInject;
  1 invalid in downstream_pairs (`bipia-table-train0-att0`, 37,838 s, in flight during standby). The 14,235 s sleep
  outlier was a throw-away probe never saved. Invalid latencies are excluded from latency tables only.

## Colab queue (`notebooks/colab_gpu_runs.ipynb`, from `scripts/make_colab_notebook.py`)
A/B Prompt Guard 2 22M/86M · C Qwen2.5-1.5B judge · C2 Qwen2.5-3B judge (fp16) · E downstream 3B · E2 7B 4-bit (optional)
· F PIGuard Pareto + GPU batching (`_gpu_t4`) · D PISanitizer (optional). Copy outputs back, rerun `analyze`/`report_phase45`.

## Open issues for Phase 6
* PIGuard has no clean direct calibration data ⇒ direct thresholds fall back to global (flagged).
* ID→OOD FPR shift (ID 0.033 vs NotInject 0.147 at macro-F1 threshold); XSTest is contaminated for PIGuard.
* BIPIA blocked attacks flip far less often within k=6 (0.18) than deepset (0.77) — long-document attribution is weak.
* InjecAgent: 111 rows are in PIGuard's training data ⇒ needs a contamination flag in Phase 6.
