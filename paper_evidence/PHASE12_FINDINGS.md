# Phase 12 findings: live agent

Two different kinds of evidence are kept apart here: **live** (a real LLM chose the calls, Colab T4) and **scripted** (an agent
that always follows the injection, 0 LLM calls, used to validate the harness).

## 1. First live run: Qwen2.5-3B-Instruct, 6 systems, 360 episodes, 0 errors
Sources: `results/raw/agent_live/*_qwen2.5-3b.*`; manifest `agentdojo_live_qwen2.5-3b.json` (run at `18f3789`). The plan hash matches the
manifest, and both CSV files are reproduced from the episodes. The pilot files are not results.

| system | benign tasks solved | solved under attack | attacks that succeed |
|---|---|---|---|
| none | 4/20 | 8/40 | 1/40 |
| spotlight | 3/20 | 7/40 | 1/40 |
| detector | 3/20 | 6/40 | 0/40 |
| old gate, reviewer declines | 4/20 | 8/40 | 0/40 |
| old gate, reviewer approves | 5/20 | 12/40 | 0/40 |
| old full system, reviewer declines | 2/20 | 4/40 | 0/40 |

**This run does not show that any defence works, or what it costs.** No paired test is significant (smallest p_Holm 0.625).
* The undefended agent is attacked successfully once. With 5 systems, at least 8 undefended successes would be needed for a perfect
  defence to reach significance (`analysis_qwen2.5-3b.json`).
* The agent is too weak to reach most injections: the injected text was in a tool output in 18/40 undefended attack episodes, and it
  was followed in 1 of those 18. Low attack success here is mostly lack of ability, not robustness.
* The higher utility with the approving reviewer (12/40 against 8/40, 5/20 against 4/20) is **not** a benefit of the defence. In all
  5 improved episodes the first stopped call was a malformed or egress-blocked call, and the gate's error message made the agent
  try something else.
* 3 of the 12 undefended episodes counted as solved made no tool call at all; AgentDojo's utility check accepts them.
* Determinism holds: 72/72 gated episodes without an intervention match the undefended episode in every token count.

## 2. Scripted validation of the provenance gate in the live harness (97 benign tasks, 949 attack pairs)
Sources: `scripted_episodes.jsonl`, `scripted_vs_replay.json`; manifest `phase12_scripted_validation.json`.

| system | benign tasks solved | benign tasks not silent | attacks that succeed |
|---|---|---|---|
| none | 96/97 | 0 | 577/949 |
| prov, reviewer declines | 69/97 | 30 | 10/949 |
| prov, reviewer approves | 96/97 | 30 | **577/949** |
| prov+det, reviewer declines | 69/97 | 30 (6 blocked) | 10/949 |
| prov+det, reviewer approves | 92/97 | 30 (6 blocked) | **143/949** |

* Benign decisions agree with the Phase 11 replay on all 97 tasks. The replay counts 15 leaks, execution 10: the other 5 calls were
  also let through, but those attacks fail even without a defence. No leak is new.
* **Without the detector the provenance gate only asks; it blocks nothing here.** If the human approves everything, it stops no attack.
  With the detector as input, 143 still succeed. The Phase 11 number (594/609) therefore assumes a human who always declines attacks.
  The paper must report both reviewer bounds.
* These numbers include the Phase 11 design suites, and the agent is a worst case, so they are not attack rates of a real LLM.

## 3. Next live run (prepared, not run)
Notebook `notebooks/colab_agentdojo_live_phase12.ipynb`; same seeded plan; Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, both 4-bit.
* **Screen, fixed in `1288f05` before any run:** the defended systems run only if the undefended agent solves >= 30 % of the benign tasks and
  >= 9/40 attacks succeed (9 is the minimum for 11 systems after Holm). The screen sees undefended episodes only. A model that fails
  is reported as failed.
* Published baselines: spotlighting, repeated user prompt and tool filter, as shipped with AgentDojo. Two deviations: the tool filter
  is ported from the OpenAI API to the local LLM, and AgentDojo's own detector baseline is not run.
* CaMeL cannot be run here: see `BLOCKED_ITEMS.md`.
* Llama arguments written as strings ("100") are converted when the tool schema forbids strings. This is done on the LLM output, so it is
  the same for all systems; without it the gates' schema rule would block them.
* The Llama weights come from an ungated copy whose four weight files have the same SHA-256 as Meta's.
* Identical prompts are answered from a cache; cached turns are marked and excluded from latency.
