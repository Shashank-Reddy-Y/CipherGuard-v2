# HANDOFF — resume point (2026-12-23, Phase 9 draft + audit; branch `research/phase8`)

Read: this file, `CLAUDE.md`, `paper_evidence/CLAIMS_LEDGER.md` (§A claims, §B overclaim bans, §E Phase 9 notes),
`paper_evidence/LITERATURE_CHECK.md`, `paper_evidence/PHASE7_FINDINGS.md`, `paper_evidence/PHASE6_FINDINGS.md`,
`paper_evidence/BLOCKED_ITEMS.md`.
Status: **Phase 9 draft written and audited** (`paper/main.tex`, audit PASS). Not pushed.
Phase 1–8 notes: git history of this file.

## Environment
Main venv `CipherGuard/` (Py 3.11.9, torch 2.16 CPU, i5-1235U, 15.7 GB). AgentDojo in `.venv_agentdojo/`.
pytest: **149 passed** (139 + 10 Phase 9 audit tests). **GNU make is NOT installed**:
`python scripts/run_evidence.py {analysis,tables,figures,evidence}` == `make <target>` (`--force-analysis` re-runs the
10k-bootstrap analysis unconditionally). **No LaTeX toolchain locally** (no pdflatex/latexmk/tectonic).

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

## Pre-flight results (Phase 9)
* `colab_results.zip`: all Colab outputs byte-identical to `results/raw/`; only the excluded 0.5B smoke test and stale
  CPU `score_*.json` manifests differ (same JSON, different whitespace). E2 (7B) never ran → no 7B claim anywhere.
* Forced re-analysis + tables + figures: raw metrics/stats/calibration byte-identical; 0 `[PENDING_COLAB_RUN]`.
* Fixes: `PHASE7_FINDINGS.md` 508 → 488 with explanation (meta rows); T2a caption (overall_clean includes NotInject;
  Holm per slice family); display names for ablation variants/MLP seeds; `ε` → `$\varepsilon$` in T4a; ledger C1/§D
  Holm wording (12 comparisons per slice family, not one family of 24); bib verification commentary moved from `note`
  to `annote` so it never prints in the reference list.

## Open items before submission
1. **Holm (1979) citation is the single remaining `[UNVERIFIED]` entry** (`holm1979simple`; JSTOR 4615733 did not load,
   no Crossref record). Paste a verified record (JSTOR stable page or the journal issue) and update `paper/references.bib`.
2. **Compile the PDF** in Overleaf / TeX Live (pdflatex + bibtex twice) — never compiled locally. Check page count
   (target 8 pages body; 10 full-width floats in the body may need trimming, e.g. move Table 5d or 4a to the appendix),
   float placement in the appendix (`\clearpage` between groups; `\extrafloats{100}`), and overfull boxes.
3. Authors/affiliation are anonymised placeholders.
4. Optional: E2 (Qwen2.5-7B 4-bit downstream) — would add a T5d row automatically if its files are added.

## Caveats carried into the paper (all present in `main.tex`, enforced by the audit)
Clean-text parity (p_Holm 0.250, not an improvement); gains on obfuscated_stress (synthetic; homoglyph slice partly
circular with the v1 confusables table); v2.1 not held-out on the 16 inspected Base64/hex rows; Phase 6 = deterministic
replay with 0 live LLM calls; confirmation tax 37 of 61 benign AgentDojo stops; Stage 3 flip ≠ sanitisation (8/10, 7/10);
beam does not beat LOO; downstream self-judged single 3B run; CPU goodput 0.00 at c=8 (2 s timeout); unpatched egress
bypasses (IPv6 literals, backslash-@, NUL, path traversal) and Unicode Tag smuggling; concurrent work 2610.03448 (no
novelty on replay); no head-to-head vs DecipherGuard; "Calibration and Deferral" (2610.20907) and PISanitizer
(2511.10720) cited as preprints.
* Untracked, intentionally not committed: `colab_results.zip`; `notebooks/colab_gpu_runs.ipynb` local edits are
  outputs of a failed local (non-Colab) run.
