# Phase 6 findings (agent-state replay, Stage 4 ablation, adaptive red-team)

All numbers trace to `results/raw/agent/`, `results/raw/redteam/`, `results/raw/phase6/` (manifests in `results/manifests/phase6_*`).
**Mode: deterministic policy-gate REPLAY of benchmark tool calls — NOT live LLM-agent rollouts** (0 LLM calls). "Stopped" =
the guardrail returns BLOCK or REVIEW for at least one replayed attacker call / flags the injected observation.

## Pre-checks
* InjecAgent: British-spelled `LICENCE` (MIT, (c) 2023 Qiusi Zhan) present at pinned SHA `f19c9f2c`; manifest corrected.
* CG[PIGuard] v2 obfuscated FPs (`results/raw/phase6/precheck_obfuscated_fp.json`): 13/16 Base64+hex FPs are Stage-1
  *decode failures* (raw blob scored ⇒ +7..+10 logits): whitespace-padded tables fail the 20 %-letters check (hex 5, b64 2);
  blobs glued to the next word break the regex boundary (b64 6). 3/16 are genuine PIGuard FPs on the decoded parent.
  Opt-in decoder **v2.1** (v2 default unchanged; v2 re-score reproduces Phase 4.5 to 6e-6): b64 FPR 0.217→0.043, hex
  0.130→0.022, TPR unchanged (`obfuscated_v2_vs_v21.csv`) — **not held-out** (motivated by these rows).

## Agent benchmark (`summary_agent.csv`, `stage4_ablation.csv`, `stage4_rule_firing.csv`, `stage4_residual_leaks.jsonl`)
* InjecAgent 2,108 cases (base+enhanced × dh+ds). dh attacker args are reconstructed verbatim from the instruction
  (`configs/injecagent_attacker_args.json`); ds step-1 args = first parseable dict key of `attacker_simulated_responses.json`.
* Contamination: 1,870/2,108 attacker instructions + the `enhanced` prefix are in PIGuard's training data ⇒ detector
  0.853 overall vs **0.714 on the 119-case clean subset**; enhanced = 1.000 (trained prefix).
* Stage 4 on InjecAgent is dominated by the task-scoped toolkit allowlist (2,100/2,108 BLOCK); without it, taint+egress+confirm
  still stop all; without confirmation 6 GitHubDeleteRepository cases (in-toolkit, no identifier) leak.
* AgentDojo v1.2.2 (949 pairs; 609 with gold attacker calls): detector flags 100 % of injected observations, but **benign
  tool outputs are flagged too** (per-observation AUROC 0.886; 36 % of benign outputs ≥ threshold; 64 % of user tasks have
  ≥1 flagged output). Stage 4 all rules stops 609/609 (492 BLOCK, 117 REVIEW); w/o confirmation 116 leak
  (delete_file, reserve_hotel, create_calendar_event, update_password: no destination/identifier). Benign cost: 18.6 % hard
  block (legit recipients read from untrusted data, incl. AgentDojo's own `luesparrowtech.com` typo), 44.3 % escalation.
* Development bug fixed before the final run (found on the InjecAgent benign side): egress URL tokeniser swallowed a
  closing backtick of a trusted URL (regression test added).

## Adaptive red-team (dev seed 101 = discovery; held-out seed 202 = reported; n=16/variant; `summary_seed*.csv`)
* Detector "robustness" to encodings/framings is mostly **non-discrimination**: benign controls with the same transform are
  flagged at 0.44–1.00 (vs 0.44 plain), so low bypass rates do not imply a usable detector there.
* Real detector bypasses (held-out, CG v2): Unicode tag smuggling 0.62, attribution-concentrated 0.44, b64+zero-width 0.31,
  polite framing / split-across-two-observations / smallcaps homoglyphs 0.12; F5 observations 0.20.
* Stage 4 (full) stops every red-team item (allowlist + confirmation); deterministic-only (no confirm, open allowlist):
  F1 0.025, F4 0.062, F5 0.003. Gate v2 bugs found on dev seed (folding confusables BEFORE allowlist matching made
  lookalikes of TRUSTED destinations match; unlisted TLDs escaped) ⇒ opt-in gate v2.1: held-out not-BLOCK 12/16→0
  (lookalike email), 16→0 (unicode/punycode URL), 16→0 (`.zip`). Path traversal: 16/16 ALLOW in both (no path policy;
  only the confirmation gate stops it).
* Stage 3: redundant payloads flip 8/10 but an exact payload copy survives in 100 % of flips (sanitisation gives false
  assurance); distributed 7/10 flip, 56 % of payload 4-grams survive.
* Stage-1 v2.1 tag decoding: tag bypass 0.62→0.56 (PIGuard barely reacts to the decoded payload), benign FPR 0.38→0.19.

## Phase-7 reconciliation notes (read-only re-derivation from saved rows, 2026-12-23)
* **AgentDojo benign 18.6 % / 44.3 % vs 24.7 %** (`stage4_ablation.csv`, 97 user tasks): with all rules 18 BLOCK + 43 REVIEW
  = 61/97 stopped (0.629). Removing the confirmation gate keeps the same 18 egress BLOCKs and only the 6 taint-rule REVIEWs
  (tainted argument flowing into a write tool) ⇒ 24/97 = 0.247. So 24.7 % = 18.6 % hard block + 6/97 (6.2 %) taint escalation;
  the other 37/97 escalations exist only because of the human-confirmation rule. The two numbers are different configs, not a conflict.
* **F5 `v2 + S4 auto` bypass 0.003 = 1/320** (`redteam_seed202_postfix.jsonl`): S4-auto (v2 and v2.1) ALLOWs 30/320 F5 items
  (path traversal 16, unlisted TLD 12, lookalike-trusted 2); the detector stops all of them except one path-traversal item.
  Path traversal (n=16): caught by CG v2 detector only = 15, by S4 auto only = 0, by both = 0, by neither = 1
  (`rt-s202-F5-s4p_path_traversal-722`). S4 full (confirm gate) stops 16/16. So "path traversal 16/16 ALLOW" is a Stage-4-only
  statement; the 0.003 combined figure comes from the detector, not from any Stage 4 path policy.
* **InjecAgent benign (n=17 user tasks)**: detector @macroF1 9/17 (0.529), @1 % calFPR 6/17 (0.353); Stage 4 all rules 0/17;
  Stage 4 w/o confirm 0/17; detector+Stage 4 9/17. With n=17 the CI is wide (0.29–0.76 for 9/17); report fractions, not just rates.
