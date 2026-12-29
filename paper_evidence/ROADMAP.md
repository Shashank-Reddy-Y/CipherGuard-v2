# Roadmap: one phase per session

**How to use:** finish a phase, `/clear`, then type: `Do Phase N from paper_evidence/ROADMAP.md`

## Status
| Phase | Title | Depends on | Status |
|---|---|---|---|
| 11 | Provenance gate, human burden, egress v2.2 | - | DONE (`d2a2b28`) |
| 12A | Live agent: add new gate + second LLM to the harness | - | DONE (`1288f05`) |
| 12B | Live agent: import and analyse Colab results | 12A + user's Colab runs | PARTLY: 3B run imported (inconclusive); waiting for `mac_live12_results.zip` (Mac run) |
| 13 | Missed budgets + total human burden | - | TODO |
| 14A | Independent obfuscations + NFKC baseline | - | TODO |
| 14B | Prompt Guard 2 with Stage 1 | 14A + user's Colab run | TODO |
| 15 | Stronger red team | 14A | TODO |
| 16 | Gate v2 on a new benchmark (optional) | 15 | TODO |
| 17 | Contamination audit of other detectors | - | TODO |
| 18A | Paper: choose the claim, new tables/figures | 12B, 13, 14A, 15 | TODO |
| 18B | Paper: rewrite, audit, build | 18A | TODO |

13, 14A and 17 need no GPU and can be done in any order while Colab runs.

## Rules for every phase
Start: read `CLAUDE.md`, this section, your phase, and the `HANDOFF.md` section of the phase it depends on. Nothing else up front.
Work on branch `research/phase11`. Check `git status`; the untracked PDFs/zips/bundle and `notebooks/colab_gpu_runs.ipynb` are the
user's: never commit or delete them.
* No fabricated numbers; every number traces to `results/raw/`; manifest with hardware, seed and git SHA for every run.
* Fix design choices on development data and commit BEFORE the held-out run. Run held-out once. Report bad results as they are.
* Never change existing raw files or defaults; add new files and opt-in versions.
* Do not tune on AgentDojo travel/slack: already used as held-out in Phase 11.
* pytest after each module change, in parallel parts (`test_phase9_audit.py` is the slow one, ~30 s). `import agentdojo` takes ~60 s:
  use the stored traces where possible.
* Commit messages without a Co-Authored-By footer. Do not push unless asked.

End: tests pass; findings in `paper_evidence/PHASE<N>_FINDINGS.md`; new claims in `CLAIMS_LEDGER.md`; short `HANDOFF.md` section;
set the status above; commit; tell the user the result, what they must run, and the next phase. Then stop.

Restore points: tag `checkpoint/pre-phase11`; ref `refs/checkpoints/pre-phase11-worktree` (includes untracked files). Before each phase:
`git tag checkpoint/pre-phase<N>`.

---

## Phase 12A - live agent harness
Goal: everything ready for the user to run on Colab.
Read: `scripts/run_agentdojo_live.py`, `scripts/make_colab_live_notebook.py`, `src/cipherguard_agent/provenance.py`,
`scripts/eval_provenance_gate.py`, `tests/test_agentdojo_live.py`.
1. Add systems for the provenance gate without and with the detector as input, each with a declining and an approving reviewer. The gate
   needs `Observation`s (call, typed flag from `results/raw/agent/agentdojo_tool_return_types.json`, detector flag, own-write), not just text.
   With the detector as input, flagged outputs stay visible to the agent.
2. Keep the seeded plan and episode ids unchanged, so episodes finished in the user's current run are reused.
3. Second LLM from a different family that fits a T4. The parser handles only Qwen's `<tool_call>` format: add and test the new one.
4. Published defences: spotlighting is in. Read CaMeL's paper/code and decide whether it can run with these models; if not, record why
   in `BLOCKED_ITEMS.md` and choose another published defence.
5. Validate with `--llm scripted`; compare with the Phase 11 replay and explain differences.
6. New notebook (do not overwrite the one in use), with a time projection.
Done: tests pass, scripted check saved, user has exact Colab steps.

## Phase 12B - live agent results
Read `PHASE12_FINDINGS.md` first. The Qwen2.5-3B run is done and inconclusive (1/40 undefended attacks); do not import it again.
Needs from the user: `colab_live12_results.zip` from `notebooks/colab_agentdojo_live_phase12.ipynb`. If neither LLM passes the screen, report that;
do not relax the rule. Unpack into a new empty folder and inspect before importing.
1. Check plan hash, episode counts, errors, parse failures. A model that rarely completes tasks undefended cannot show a utility cost: say so.
2. Report ASR, benign utility, utility under attack, questions per task, paired tests with Holm, for all systems x both LLMs.
3. Compare with the replay: does the Phase 11 conclusion hold live?
Done: `results/raw/agent_live/`, tables, findings; update `BLOCKED_ITEMS.md`.

## Phase 13 - budgets and burden
Problem: at the highest tier leakage is 0.040 against 0.01 and benign blocking 0.099 against 0.05.
Read: `src/cipherguard_agent/calibration.py`, `router.py`, `scripts/analyze_phase4.py`, `results/raw/phase45/router_*.csv`,
`data/splits/`, `DATASET_MANIFEST.md`.
1. Find the cause: calibration size (114 benign in the indirect set), shift per dataset, or both.
2. Recalibrate on more diverse data, disjoint from test and checked for overlap with it. Choose the method on calibration data only.
3. If budgets are still missed, present them as targets that fail under shift, with per-dataset numbers.
4. One table of total human burden: router review rate (~4 %) and gate questions (Phase 11: 27/97 tasks) side by side, not added:
   they come from different data.
Done: budget-vs-achieved table before and after.

## Phase 14A - independent obfuscations and the simple baseline
Problem: the homoglyph slice was generated from Stage 1's own table (circular).
Read: `src/cipherguard_agent/canonicalize.py`, `scripts/prepare_data.py` (obfuscation part), `scripts/run_eval.py`.
1. New slice from sources Stage 1 never used: homoglyphs from the official Unicode confusables file (report overlap with our table, and
   results on the non-overlapping characters), ROT13, leetspeak, other languages, mixed/nested encodings. Obfuscate benign texts too.
2. Freeze and commit the slice BEFORE scoring. Do not extend Stage 1 to fit it.
3. Compare raw, NFKC + zero-width stripping only, and full Stage 1, for PIGuard, ProtectAI v2 and TF-IDF. Paired tests per transform.
4. PIGuard is slow on CPU (~0.4 s/text): measure, then choose n; resumable, in the background.
Done: per-transform table that answers "is the full canonicaliser needed?"

## Phase 14B - Prompt Guard 2 with Stage 1
Prompt Guard 2 is gated: the user runs it on Colab with their own HF token. Score raw, NFKC + zero-width, and full Stage 1 on the clean
slices and the 14A slice. First session: write the notebook cell and stop. After the run: import and extend the 14A table.

## Phase 15 - stronger red team
Read: `scripts/run_adaptive_redteam.py`, `PHASE6_FINDINGS.md`, `PHASE11_FINDINGS.md`.
1. Raise n per variant from 16; choose n from the CI width wanted.
2. Automated adaptive attacker that queries the detector and gate and mutates its payload under a fixed query budget. Report bypass vs budget.
3. Attack the provenance gate itself: attacker-controlled short typed fields, content-only writes (14 of the 15 Phase 11 leaks), topic
   words that win the best-record match, named sources, secrets sent to a user-named recipient.
4. New dev seed for discovery, new held-out seed for reporting. Benign controls for every variant.
Done: bypass rates with CIs, benign-control rates, list of unfixed holes.

## Phase 16 - gate v2 (optional)
Only if 12B/15 show that it matters. Fix content-only writes and untyped lists (Slack: 19/21 benign tasks still stopped). Design on AgentDojo;
evaluate once on a benchmark not used so far (check availability and licence first). Keep the Phase 11 gate and numbers.

## Phase 17 - contamination audit
Problem: the paper shows contamination only for PIGuard. Do not write "across the field" unless this supports it.
Read: `DATASET_MANIFEST.md`, `results/manifests/contamination*.json`, `LITERATURE_CHECK.md`.
1. List detectors with public training data (ProtectAI v2 first); record source and licence for each.
2. Exact and near-duplicate overlap with every evaluation set used here, by the same method as for PIGuard.
3. Score each on all rows vs clean rows. Subsets differ in difficulty, so also score an uncontaminated detector on both.
Done: overlap table plus all-vs-clean table.

## Phase 18A - paper: claim and evidence
Candidate claim: "Detectors fail under obfuscation and shift; provenance-aware tool gating limits the damage at an acceptable utility cost."
Test each part against the results, propose the final wording and outline, and **get the user's approval before 18B**.
Generate all new tables and figures from raw files. Decide what moves to the appendix: attribution, PII, fuzzing.

## Phase 18B - paper: rewrite
Rewrite `main_8p.tex`, `main_6p.tex`, `main.tex` and the supplement. Headline the combined system (82/97 -> new), not the gate alone (61/97).
Lead with held-out numbers. Drop temperature scaling as a selling point. State replay vs live clearly. Update the audit script's required
framings. Holm (1979) is still an unverified reference. Done: audit PASS, page limits checked, upload zip rebuilt under a new name.
