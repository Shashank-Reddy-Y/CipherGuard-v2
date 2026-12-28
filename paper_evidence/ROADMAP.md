# Roadmap after Phase 11 (one phase per session; commit and update HANDOFF.md at the end of each)

Restore point: tag `checkpoint/pre-phase11` (code), ref `refs/checkpoints/pre-phase11-worktree` (code + untracked files).

| Phase | Work | Needs | Done when |
|---|---|---|---|
| 11 (done) | Provenance gate, detector as input, burden, egress v2.2 | CPU | `PHASE11_FINDINGS.md` |
| 12 | **Live agent.** Import the running notebook's results. Add `prov` / `prov_det` systems (deny + approve) to `run_agentdojo_live.py` under the same seeded plan, so that finished episodes are reused. Second LLM. CaMeL: check feasibility on these models first; spotlighting is already in. | Colab T4 | ASR, utility, utility under attack for all systems x 2 LLMs |
| 13 | **Budgets + burden.** Recalibrate tiers on more diverse data disjoint from test; otherwise report the budgets as targets that fail under shift. Router and gate burden in one table. | CPU | leakage and block vs budget table |
| 14 | **Obfuscation + baselines.** Independent homoglyphs (full Unicode confusables), ROT13, leetspeak, other languages, mixed encodings. Baselines: NFKC + zero-width stripping; Stage 1 + Prompt Guard 2. | CPU; Colab + HF token for Prompt Guard 2 | per-transform table |
| 15 | **Red team.** More samples per variant; automated adaptive attacker, including attacks on typed fields and content-only calls (the Phase 11 leaks). | CPU, maybe Colab | bypass rates with CIs |
| 16 | **Gate v2 (optional).** Fix content-only writes and untyped lists. travel/slack are now seen: evaluate on a new benchmark. | CPU | new held-out numbers |
| 17 | **Contamination audit** of other detectors with public training data (ProtectAI v2 first). | CPU, downloads | overlap + clean-subset table |
| 18 | **Paper.** Choose the one claim from the results; move attribution, PII, fuzzing to the appendix; drop temperature scaling as a selling point; abstract reports the combined system (82/97 -> new), not the gate alone. | results of 12-15 | audit PASS |
