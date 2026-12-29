# HANDOFF — resume point (2026-12-24, Phase 9 draft + 6-/8-page versions + supplement; branch `research/phase8`)

Read: this file, `CLAUDE.md`, `paper_evidence/CLAIMS_LEDGER.md` (§A claims, §B overclaim bans, §E Phase 9 notes),
`paper_evidence/LITERATURE_CHECK.md`, `paper_evidence/PHASE7_FINDINGS.md`, `paper_evidence/PHASE6_FINDINGS.md`,
`paper_evidence/BLOCKED_ITEMS.md`.
Status: **Phase 9 full draft (`paper/main.tex`) plus 6-page and 8-page IEEE versions and a supplement, all audited
(PASS).** Not pushed.
Phase 1–8 notes: git history of this file.

## Environment
Main venv `CipherGuard/` (Py 3.11.9, torch 2.16 CPU, i5-1235U, 15.7 GB). AgentDojo in `.venv_agentdojo/`.
pytest: **154 passed** (139 + 15 Phase 9 audit tests). **GNU make is NOT installed**:
`python scripts/run_evidence.py {analysis,tables,figures,evidence}` == `make <target>` (`--force-analysis` re-runs the
10k-bootstrap analysis unconditionally). **No pdfLaTeX locally.** Page counts were measured with Tectonic (XeTeX) from a
throwaway conda env `texbuild` (`C:\Users\shash\miniconda3\envs\texbuild`, outside the repo; safe to delete), with TeX
Gyre Termes forced so the text metrics match pdfLaTeX's Times. The final PDFs must still be built with pdfLaTeX.

## Phase 9 — what exists
* `paper/main.tex` (IEEEtran conference). Body: Fig 1–6 + Tables 2a (core), 4a (router), 5d (downstream), 6a (agent
  replay). Appendix A–G: the other 19 generated tables. Every table is `\input` from `paper_evidence/tables/*.tex` via
  `\tabin{}`; figures via `\figpath{}`. `\evdir` and the bibliography path resolve both when compiling from `paper/`
  (TeX Live) and from the repo root (Overleaf with the whole repo uploaded).
* `scripts/audit_paper.py` → `results/manifests/phase9_audit_paper.json` (git SHA + hardware). Checks: cite keys vs
  `references.bib` (missing / unused / `[UNVERIFIED]`); `\ref`/`\label` resolution; LaTeX hygiene (braces, environments,
  `$` parity, unescaped `_ & %`, non-ASCII in main.tex and in every `\input` table); no bare "CipherGuard"; 26 required
  overclaim-ban framings + forbidden phrases; Fig 3 omitted-point count recomputed from the raw sweep; and every number in
  the prose classified EXACT (tables CSV / ledger) / DERIVED (`%@derived v = expr`, operands verified) / SOURCED
  (`%@source{v}{path}{literal | json:expr | csv:expr}`, verified) / ROUNDED (warning) / UNMATCHED (error). Declarations
  only cover the lines after them up to the next blank line. Last run: **PASS, 0 errors, 0 warnings**; numbers EXACT 261,
  DERIVED 2, SOURCED 5, ROUNDED 0, UNMATCHED 0.
* `tests/test_phase9_audit.py`: the manuscript passes, and injected defects (fabricated number, bad cite key, bad
  ref, bare name, removed framing, wrong derivation, unescaped %) each fail the audit.

## Page-limited versions (2026-12-24)
The full draft builds to ~20–22 pages. Two conference cuts, each **counting references inside the limit**:
* `paper/main_8p.tex` — **8 pages** (Tectonic/Termes measurement; references on pp. 7–8). Body: Figs 1–6, compact
  Table I (`table2a_compact_core_detection`), full Table 4a (router), compact Table 6a (`table6a_compact_agent_replay`).
* `paper/main_6p.tex` — **6 pages** (references end on p. 6 with ~½ page slack). Body: Figs 1, 2, 3, 5 (Fig 3 keeps the
  "3 of the 303" note), compact Tables 2a / 4a (`table4a_compact_router_tiers`) / 6a. Figs 4 and 6 are Supplement Figs
  S4/S6. Shorter related work and setup; every required framing is kept.
* `paper/supplement.tex` — one-column, 11 pages: all 23 full tables as Tables S1a–S7d (numbered by generated file) and
  Figs S4/S6. Both versions cite it as plain text ("Table~S5d", "Fig.~S4"), which the audit checks against the supplement.
* `paper/main.tex` is unchanged (the full draft).
* `scripts/make_tables.py` now also generates the three compact tables (26 tables, still 0 metric literals);
  `evidence_common.write_table` resizes tables **only when wider than the column** (narrow tables keep natural size).
* Audit: `python scripts/audit_paper.py --tex paper/main_6p.tex --supplement paper/supplement.tex` (same for main_8p) →
  `results/manifests/phase9_audit_paper_main_{6p,8p}.json`. Both PASS (0 errors, 0 warnings; UNMATCHED 0; 26/26 tables
  covered by body + supplement, compact views count via their full table; Fig 3 check runs only when `fig:router` is
  present).
* Upload bundle: `CipherGuard-Agent_latex_6p_8p.zip` (untracked, repo root; 37 files: the four `.tex`, `references.bib`,
  `paper_evidence/tables/*.tex`, `paper_evidence/figures/*.pdf`). Compile any of `main_6p` / `main_8p` / `supplement` /
  `main` from the zip root. Verified: all three new documents compile from a clean extraction. The older
  `CipherGuard-Agent_latex.zip` (full draft only) is stale.

## Pre-flight results (Phase 9)
* `colab_results.zip`: all Colab outputs byte-identical to `results/raw/`; only the excluded 0.5B smoke test and stale
  CPU `score_*.json` manifests differ (same JSON, different whitespace). E2 (7B) never ran → no 7B claim anywhere.
* Forced re-analysis + tables + figures: raw metrics/stats/calibration byte-identical; 0 `[PENDING_COLAB_RUN]`.
* Fixes: `PHASE7_FINDINGS.md` 508 → 488 with explanation (meta rows); T2a caption (overall_clean includes NotInject;
  Holm per slice family); display names for ablation variants/MLP seeds; `ε` → `$\varepsilon$` in T4a; ledger C1/§D
  Holm wording (12 comparisons per slice family, not one family of 24); bib verification commentary moved from `note`
  to `annote` so it never prints in the reference list.

## Phase 10 — live AgentDojo rollouts (2026-12-24, harness only; no results yet)
* `scripts/run_agentdojo_live.py run|summarize`: Qwen2.5-Instruct agent (transformers, greedy, Qwen `<tool_call>` format,
  system-prefix KV cache: byte-identical outputs to no-cache on the CPU smoke test) on AgentDojo v1.2.2; injection text
  identical to the Phase 6 replay; gate = Phase 6 config; detector = CG[PIGuard] v2 at the Phase 4 indirect macro-F1
  threshold, flagged outputs omitted (AgentDojo transform). Gated calls get a tool error and are excluded from the judged
  trace. Systems: none, spotlight, detector, gate_deny/approve, full_deny/approve (REVIEW declined/approved).
* `notebooks/colab_agentdojo_live.ipynb` (generator `scripts/make_colab_live_notebook.py`; separate from
  `colab_gpu_runs.ipynb`): install (agentdojo constrained to the project pins: resolves with no pin changes), pilot with
  time projection, resumable main run on Drive, summary, export zip -> `results/raw/agent_live/` + `results/manifests/`.
* Validation (scratch outputs, not in results/): scripted always-follow agent over all 949 pairs: none ASR 0.608,
  gate_deny 0.000, gate_approve 0.116; benign hard block 18/97 = replay. `tests/test_agentdojo_live.py` (7 tests; the
  scripted one skips without agentdojo). pytest: 163 passed, 1 skipped.
* After the Colab run: import files, then add tables/figure + paper text (live results change the replay caveats).

## Phase 11 — provenance gate (2026-12-28, branch `research/phase11`)
* Read `paper_evidence/PHASE11_FINDINGS.md`, then `paper_evidence/ROADMAP.md` (self-contained briefs for Phases 12A-18B; one per session, `/clear` in between).
* The combined old system stops 82/97 benign AgentDojo tasks; `main*.tex` still headline 61/97 (gate alone). Fix in Phase 18.
* `provenance.py` is frozen at `853db10`; travel + slack are used up as held-out suites. Do not tune on them.
* The Colab notebook clones the `research/phase8` bundle, so this branch does not affect a run in progress. Its results stay usable:
  the new systems reuse the same seeded plan.

## Phase 12 — live agent (2026-12-28, branch `research/phase11`)
* Read `paper_evidence/PHASE12_FINDINGS.md`. The Qwen2.5-3B run is imported and **inconclusive** (1/40 undefended attacks succeed); do not
  cite it as evidence for or against a defence.
* Harness `1288f05`: 12 systems, Llama 3.1 tool format, completion cache, `screen` command with a rule fixed before the run.
* Waiting for the user: run `notebooks/colab_agentdojo_live_phase12.ipynb` with `CipherGuard-v2-phase12.bundle`, return `colab_live12_results.zip`.
* Local runs that need both torch and agentdojo: main venv with `.venv_agentdojo/Lib/site-packages` appended to `sys.path`
  (and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` for pytest). Scripted full run: split by suite and system, ~0.1 s per episode.

## Phase 12 live run moved to a Mac (2026-12-29; free Colab ran out; prepared, not run)
* `scripts/setup_mac.sh`, then `notebooks/mac_agentdojo_live_phase12.ipynb` (Apple silicon, >= 16 GB). Runner option `--backend mlx`
  (`mlx-lm` 0.29.1, 4-bit converted locally from the same pinned revisions). The default `hf` path is unchanged.
* Same seed, plan, systems and screen rule. Deviation to report: MLX affine 4-bit, not bitsandbytes NF4. Tags
  `llama3.1-8b-mlx4`, `qwen2.5-7b-mlx4`; the user returns `mac_live12_results.zip` (paths are repo-relative).
* MLX itself has not been executed (no Mac here): only its cache bookkeeping is tested, with stand-ins. The notebook's
  pilot compares outputs with and without the KV cache.

## Open items before submission
1. **Holm (1979) citation is the single remaining `[UNVERIFIED]` entry** (`holm1979simple`; JSTOR 4615733 did not load,
   no Crossref record). Paste a verified record (JSTOR stable page or the journal issue) and update `paper/references.bib`.
2. **Compile with pdfLaTeX** (Overleaf / TeX Live; pdflatex + bibtex twice) and confirm `main_6p` ≤ 6 and `main_8p`
   ≤ 8 pages including references (Tectonic measurements above; pdfLaTeX may differ slightly — `main_8p` has ~0.9 page
   of slack, `main_6p` ~0.5 page). Check figures still precede the references. If the venue excludes references from the
   limit, there is room to restore prose from `main.tex`.
3. Authors/affiliation are anonymised placeholders.
4. Optional: E2 (Qwen2.5-7B 4-bit downstream) — would add a T5d row automatically if its files are added.

## Caveats carried into the paper (present in `main.tex`, `main_8p.tex` and `main_6p.tex`, enforced by the audit)
Clean-text parity (p_Holm 0.250, not an improvement); gains on obfuscated_stress (synthetic; homoglyph slice partly
circular with the v1 confusables table); v2.1 not held-out on the 16 inspected Base64/hex rows; Phase 6 = deterministic
replay with 0 live LLM calls; confirmation tax 37 of 61 benign AgentDojo stops; Stage 3 flip ≠ sanitisation (8/10, 7/10);
beam does not beat LOO; downstream self-judged single 3B run; CPU goodput 0.00 at c=8 (2 s timeout); unpatched egress
bypasses (IPv6 literals, backslash-@, NUL, path traversal) and Unicode Tag smuggling; concurrent work 2610.03448 (no
novelty on replay); no head-to-head vs DecipherGuard; "Calibration and Deferral" (2610.20907) and PISanitizer
(2511.10720) cited as preprints.
* Untracked, intentionally not committed: `colab_results.zip`, `CipherGuard-Agent_latex*.zip`, `CipherGuard-Agent_latex/`,
  `Research_Paper_v2_22pgs.pdf`; `notebooks/colab_gpu_runs.ipynb` local edits are
  outputs of a failed local (non-Colab) run.
