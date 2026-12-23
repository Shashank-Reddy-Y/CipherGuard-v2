# HANDOFF — resume point (2026-12-23, end of Phase 6; branch `research/phase6` from `c4c358a`)

Read: this file, `CLAUDE.md`, `paper_evidence/PHASE6_FINDINGS.md`, `paper_evidence/DATASET_MANIFEST.md`, `paper_evidence/BLOCKED_ITEMS.md`.
Next: **Phase 7** (latency/throughput/concurrency, API/fuzz tests) — NOT started; wait for go-ahead. Phase 1–5 notes: git history of this file.

## Environment
Main venv `CipherGuard/` (Py 3.11.9, torch CPU, i5-1235U). AgentDojo lives in a SEPARATE venv `.venv_agentdojo/` (`agentdojo==0.1.35`,
gitignored) used only by `scripts/export_agentdojo_replay.py`. pytest: 116 passed. Keep the display on during CPU runs (Modern Standby).

## Phase 6 — what exists
* `src/cipherguard_agent/toolgate.py`: Stage 4 gains opt-in egress/argument validator + confirmation gate; every rule recorded in
  `rule_hits` (exact ablation via `decision_without`). `egress_version="v2.1"` = red-team fixes (no confusable folding for allowlist
  matching; any-TLD hosts in destination params). Defaults reproduce Phase 1–5 behaviour.
* `src/cipherguard_agent/canonicalize.py`: `decoder="v2.1"` opt-in (whitespace-aware letter ratio, glued-blob trimming, tag chars → ASCII).
  v2 default unchanged (0 mismatches on 3,682 stored rows).
* `src/cipherguard_agent/agent_policy.py`: verb-rule privilege tiers (+2 URL-fetch overrides), InjecAgent/AgentDojo registries.
* Scripts: `run_agent_benchmark.py` (InjecAgent 2,108 + AgentDojo 949 replay), `run_adaptive_redteam.py --seed S [--post-fix]`,
  `phase6_precheck.py`, `phase6_common.py` (PIGuard sha1 score cache, thresholds from Phase 4 calibration, bootstrap).
* Raw: `results/raw/agent/`, `results/raw/redteam/` (seed 101 dev, seed 202 held-out with v2 vs v2.1), `results/raw/phase6/`.

## Key caveats to carry into the paper
* Everything is **policy-gate replay**, not live agent rollout — never report it as end-to-end ASR/utility.
* InjecAgent dh attacker args are reconstructed (`configs/injecagent_attacker_args.json`); ds step-1 args = first dict key of the
  simulated responses; 1,870/2,108 instructions + the enhanced prefix are in PIGuard training data (clean subset n=119).
* PIGuard's Phase-4 threshold does not transfer to tool outputs: AgentDojo benign outputs flagged 36 % (AUROC 0.886).
* Red-team encodings/framings: benign controls flagged 0.44–1.0 ⇒ "low bypass" there is non-discrimination, not robustness.
* Stage 4 headline depends on the confirmation gate (human-in-the-loop) and the toolkit allowlist; deterministic-only residuals:
  AgentDojo 116/609 identifier-free state mutations; path traversal 16/16.
* v2.1 Stage-1 obfuscated numbers are not held-out; v2.1 gate/decoder were evaluated held-out only on red-team seed 202.

## Open items before Phase 7 / paper
* Live agent rollouts (AgentDojo/InjecAgent) need an API key or a Colab tool-calling-model cell (not written yet; BLOCKED_ITEMS).
* Phase 5 Colab queue (cells A–F) still pending; Prompt Guard 2 still gated.
* Phase 7 inputs: Stage-4 per-call latency is not yet timed; red-team/agent manifests record model seconds only.
