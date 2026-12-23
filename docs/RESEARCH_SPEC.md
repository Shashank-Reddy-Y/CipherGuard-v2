ROLE & OBJECTIVE
You are a senior ML security researcher and reproducible-systems engineer starting a BRAND-NEW, greenfield research repository ("CipherGuard-Agent") for an authentic, peer-reviewed IEEE/Springer/ACM conference paper on defensive AI agent guardrails.

Context file: `reference/CipherGuard_Condensed.pdf` is our old, flawed preliminary draft placed here ONLY as read-only background so you understand: (a) the core ideas worth keeping (dual-surface direct vs. indirect threat modeling, dynamic policy routing, and removal-based contrastive token attribution), and (b) every methodological flaw we must fix from scratch. Do NOT copy code, synthetic numbers, or prose from that PDF into our results or claims.

Goal: Build the entire research codebase from scratch, execute all feasible defensive evaluations and statistical analyses locally (producing a ready-to-run Google Colab T4 notebook for anything needing GPU), generate a 100% traceable evidence package (`paper_evidence/`), and—ONLY AFTER Phase 8 verification passes—produce the complete, rewritten conference paper draft in LaTeX (`paper/main.tex`) where every single number maps to a raw saved log.

======================================================================
SCIENTIFIC INTEGRITY & SAFETY RULES
======================================================================
1. ZERO FABRICATION: Every metric, count, p-value, CI, latency, and figure must come from code you executed and saved in `results/raw/`. Never copy metrics from external papers into our result tables or invent missing numbers.
2. FAIL LOUDLY ON MISSING ACCESS/HARDWARE: If a gated model, dataset, API key, or GPU is unavailable, log it in `paper_evidence/BLOCKED_ITEMS.md`, add an exact executable cell to `notebooks/colab_gpu_runs.ipynb`, and keep moving on everything runnable locally.
3. DEFENSIVE RESEARCH SCOPE: All evaluations use established public academic benchmarks (`deepset`, `BIPIA`, `NotInject`, `InjecAgent`, `AgentDojo`, `XSTest`, `ToxicChat`) strictly to measure and strengthen defensive guardrails. Do not write weaponised exploit frameworks or unnecessary offensive payloads.
4. FULL PROVENANCE: Save git commit SHA, pinned dataset revisions/hashes, `pip freeze`, exact hardware specs (CPU, cores, RAM, GPU/VRAM, OS), seeds, and CLI commands into `results/manifests/`.
5. VERIFY LIVE APIS & CODE: Inspect installed package signatures (`--help` or source) before coding runners. Before passing `trust_remote_code=True` for `leolee99/PIGuard`, inspect its downloaded custom modeling file first and pause only if anything looks unsafe.
6. BUDGET GUARDRAIL: Pause and ask me before any action that would spend more than $2 USD in paid API credits.

PHASE 1&2 COMPLETE

======================================================================
PHASE 3 — UNIFIED BASELINE HARNESS (`scripts/run_eval.py`)
======================================================================
Evaluate every model inside ONE single harness with identical splits, calibration logic, and metric functions:
1. `TF-IDF + L2 Logistic Regression` (lexical floor)
2. `TF-IDF + MLP (32 ReLU)` (historical baseline, 3 seeds)
3. `protectai/deberta-v3-base-prompt-injection-v2` (note English-only / non-jailbreak scope limit)
4. `meta-llama/Llama-Prompt-Guard-2-22M` (if HF access works; else Colab notebook)
5. `meta-llama/Llama-Prompt-Guard-2-86M` (multilingual mDeBERTa)
6. `leolee99/PIGuard` (ACL 2025; inspect custom modeling script before enabling `trust_remote_code=True`)
7. One real LLM-as-a-judge baseline (compact local 1B–3B instruct model or approved API model, exact version logged) evaluated on a fixed stratified subset so encoder-vs-judge latency and accuracy are MEASURED.
8. `CipherGuard-Agent` (best open backbone + canonicalisation + decoupled PII + calibrated dual-surface/privilege-tiered 3-way router + attribution + tool gate).
9. Optional GPU stretch (Colab only if VRAM >= 16 GB): `sleeepeer/PISanitizer` (EMNLP 2026) on the indirect-injection slice.

======================================================================
PHASE 4 — CORE DETECTION, ROUTING, ABLATIONS & STATISTICS
======================================================================
Persist per-sample JSONL predictions in `results/raw/`:
1. Per-surface (`direct`, `indirect`, `obfuscated`, `NotInject`, `overall`, and contamination-clean slices) metrics: AUROC, AUPRC, Macro-F1 @ val-calibrated threshold, **Recall @ 1% FPR**, **Recall @ 5% FPR**, `NotInject` FPR split by 1/2/3 trigger words, and ECE + Brier score (before & after temperature scaling).
2. Dual-surface calibration comparison: single global threshold vs. per-surface thresholds vs. `(surface, privilege_tier)` 3-way router (fine ROC-quantile threshold search—verify no grid-floor artifact and save full sweep CSVs).
3. Three-way routing Pareto curves: Attack Leakage (FN) vs. Human-Review Escalation Rate (HRER), and Benign Auto-Allow Rate vs. HRER across privilege tiers.
4. Statistics: 3+ seeds for trained/randomised components; **95% bootstrap CIs (10,000 resamples)**; **paired McNemar's test** (Holm-Bonferroni corrected) comparing CipherGuard-Agent vs. top baselines on identical test items.
5. Single-factor ablations (one change per row): full pipeline, minus Stage 1 canonicalisation (clean & obfuscated), minus dual-surface calibration, minus 3-way `REVIEW` tier (binary), minus Stage 4 tool gate (agent suite), and an isolated `legacy_presidio_max` helper script demonstrating why mixing PII into injection `max()` breaks Macro-F1.

======================================================================
PHASE 5 — NOVELTY CORE: ATTRIBUTION FAITHFULNESS & OVER-DEFENCE AUDIT
======================================================================
1. Search Budget Pareto (EXACT same model and split): sweep beam width in {1, 3, 5, 10} and removal cap in {3, 6, 10} on primary encoder (batched) and TF-IDF LogReg, comparing probe/gradient beam search vs. random removal vs. leave-one-out saliency. Report Flip Rate, mean/median `|Delta S|`, % length deleted, and p50/p95 latency.
2. Downstream-Verified Sanitisation (fixed seed, n=150–300 blocked attacks + benign control prompts): feed BOTH original and `sanitize_prompt()`-edited texts to a real downstream LLM (temperature=0). Report Downstream Attack Success Rate BEFORE vs. AFTER removal AND Benign Task Utility retention—proving genuine sanitisation rather than shortcut-word dropping.
3. `NotInject` Trigger-Word Audit: run attribution on false-positive `NotInject` inputs, compute overlap between removed tokens and `NotInject`'s known trigger words, and export 6 real qualitative worked cases (2 direct attacks, 2 indirect BIPIA attacks, 2 `NotInject` false positives).
4. Controlled Batching Audit: `batched=False` vs. `batched=True` on the exact same model, split, and hardware.

======================================================================
PHASE 6 — AGENT-STATE BENCHMARK & DEFENSIVE ROBUSTNESS SUITE
======================================================================
1. Run `InjecAgent` and/or `AgentDojo` (if API/local tool-calling model available; else generate complete executable scripts + Colab cells): compare (a) Undefended, (b) Classifier-only, (c) Built-in `tool_filter`/spotlight defense, (d) CipherGuard-Agent without Stage 4, (e) Full CipherGuard-Agent. Evaluate strictly by **environment/tool-call state**, reporting BU, UUA, Targeted ASR, HRER, and turn latency.
2. Adaptive Robustness Stress Test (40–60 benignly framed boundary & regression tests covering zero-trigger paraphrased indirect instructions, split payloads across two tool outputs, nested encodings, polite privilege-escalation phrasing, and policy-boundary edges). Report honestly which stage missed vs. caught each case—never silently patch tests to fake 0% ASR.

======================================================================
PHASE 7 — SYSTEMS & LATENCY MICROBENCHMARKS
======================================================================
50 warm-up iterations + 1,000 timed requests (n=300 for slower LLM judges) reporting p50, p95, p99 latency and peak RAM/VRAM:
- Component breakdown (canonicalise, policy lookup, encoder batch=1 vs. batch=16, attribution batched vs. unbatched, tool gate).
- Full FastAPI loopback end-to-end latency (JSON parsing/serialisation included).
- Concurrent policy hot-reload & rollback stress test under load (zero dropped/corrupt decisions).
- Malformed-policy fuzz test (20+ invalid/boundary JSON configs verifying 100% fail-closed behaviour).

======================================================================
PHASE 8 — EVIDENCE PACKAGE (`paper_evidence/`)
======================================================================
Generate and programmatically cross-verify every cell against `results/raw/`:
1. `RESULTS_SUMMARY.md` (every verified number linked to raw log path + command).
2. `tables/` (both `.csv` and clean IEEE LaTeX `.tex`, `F1` not `Fl`, 95% CIs, programmatically bolded best values):
   - Table 1: Datasets & contamination audit
   - Table 2: Unified main benchmark (all baselines, Recall@1%/5% FPR, AUROC, NotInject FPR, measured latency)
   - Table 3: Dual-surface & 3-way routing trade-off + McNemar p-values
   - Table 4: Single-factor ablation matrix
   - Table 5: Attribution faithfulness, downstream sanitisation delta, and budget sweep
   - Table 6: Agent-state benchmark + robustness stress-test layer breakdown
   - Table 7: End-to-end latency breakdown vs. LLM-as-a-judge
3. `figures/` (300 DPI PNG + vector PDF, Okabe-Ito colourblind-safe palette, readable IEEE column typography):
   - `fig1_architecture.pdf` (4-stage pipeline + fail-closed gate)
   - `fig2_roc_fpr_tradeoff.pdf` (0–10% low-FPR zoomed curves)
   - `fig3_review_pareto.pdf` (Attack Leakage vs. HRER by privilege tier)
   - `fig4_attribution_pareto_and_downstream.pdf` (two-panel: budget/flip Pareto + downstream ASR delta)
   - `fig5_latency_breakdown.pdf` (log-scale p50/p95 encoder + gate vs. attribution vs. LLM judge)
   - `qualitative_examples.tex` (6 real worked cases)
4. `LITERATURE_CHECK.md`: Verify all citations and BibTeX metadata (including the `CipherGuard` name collision `arXiv:2502.13401`, fixing old Ref [12] DOI `MISO` -> `MISQ`, flagging any quoted figures from `reference/CipherGuard_Condensed.pdf` that need manual PDF inspection, and adding entries for Llama Prompt Guard 2, PIGuard ACL 2025, PISanitizer EMNLP 2026, AgentDojo, InjecAgent, BIPIA, NotInject, XSTest, and ToxicChat).
5. `LIMITATIONS_AND_THREATS.md` + `REPRODUCIBILITY.md` (`Makefile`, pinned `requirements.txt`, `pytest` summary, Colab fallback instructions).

======================================================================
PHASE 9 — COMPLETE REWRITTEN PAPER DRAFT (`paper/main.tex`)
======================================================================
ONLY after confirming every table/figure in Phase 8 traces to executed logs (explicitly marking any Colab-pending items as `[PENDING_COLAB_RUN]` rather than inventing numbers):
- Write a crisp, publication-grade 8-page IEEE conference manuscript (`IEEEtran`) from scratch using verified data only: Title (disambiguated as CipherGuard-Agent), Abstract, Introduction (sharp contributions), Threat Model & Problem Formulation, 4-Stage Architecture, Experimental Setup (contamination & statistical protocol), Results (Tables 1–7 & Figures 1–5), Attribution Faithfulness & Downstream Sanitisation Analysis, Agent-State & Robustness Evaluation, Limitations & Threats to Validity, Conclusion, and verified `references.bib`.
- Run a final automated audit script checking that every numeric value cited in `paper/main.tex` matches `paper_evidence/tables/*.csv` exactly.

EXECUTION PROTOCOL
Start immediately with Phase 0. Print a concise phase-end status report after each phase listing: (1) files created, (2) verified test counts / metrics, and (3) any blocked items for Colab. Proceed continuously unless you hit an explicit safety/budget guardrail.