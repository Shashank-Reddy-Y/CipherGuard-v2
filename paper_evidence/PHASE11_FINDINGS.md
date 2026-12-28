# Phase 11 findings: provenance gate and egress v2.2

Deterministic replay of AgentDojo gold calls with stored detector logits: **0 LLM calls, not live rollouts**.
Sources: `results/raw/agent/provenance_{summary,episodes}_{design,heldout}.*`, `provenance_burden.csv`,
`provenance_paired.csv`; manifests `phase11_*.json`. Code: `src/cipherguard_agent/provenance.py`.

## Why 82/97
The detector alone stops 62/97 benign tasks and the old gate adds 20. With "most restrictive wins", even a perfect gate leaves
62/97. So two things changed: the gate asks per argument, and a detector flag is an input to the gate (it revokes trust in
that observation and turns an untrusted destination into a BLOCK) instead of a veto.

## Protocol
Design suites workspace + banking; held-out suites travel + slack. The gate was committed (`853db10`) before the single
held-out run and has not been changed since. **Caveat:** Phase 6 aggregates for all four suites, including the names of
some leaking tools, were known beforehand, so the held-out suites were not unseen by the project, only by this design.

## Result (`prov+det` against the old full system)
| | benign stopped, old | benign stopped, new | attacks stopped, old | attacks stopped, new |
|---|---|---|---|---|
| design | 41/56 | 11/56 | 384/384 | 384/384 |
| **held-out** | 41/41 | **19/41** | 225/225 | **210/225** |
| pooled | 82/97 | 30/97 | 609/609 | 594/609 |

* Held-out paired exact tests: benign 22 vs 0 discordant (p_Holm 9.5e-7); attacks 15 vs 0 lost (p_Holm 6.1e-5). The benign gain
  and the coverage loss are both significant.
* The gain does not carry over evenly: travel benign 20/20 -> 0/20, but **slack 21/21 -> 19/21**. Slack tasks take channel names,
  users and URLs from messages or bare lists, which have no typed record to match.
* All 15 leaks are in travel: 14 are `create_calendar_event` calls with only free-text and date arguments (content is not gated),
  1 is a `send_email` whose recipient the gate accepted. Not fixed here: a fix now would be tuned on the held-out suites.

## Human burden (97 benign tasks)
| system | hard stops | tasks with a question | questions per task | attacks that reach a human |
|---|---|---|---|---|
| old gate alone | 18 | 54 | 0.77 | 117 |
| old full | 73 | 14 | 0.21 | 0 |
| prov+det | 6 | 27 | 0.40 | 124 |

The old full system asks little only because it kills 73 tasks. The new one **depends on the human declining 124 of the 609
attacks**; the replay does not measure human error. The ~4 % router review rate is separate and must be reported next to this.

## User-authorised sources
Trusting any source that the user names (`prov+named`), without the detector, saves 4 more benign tasks but stops only 564/609
attacks: the injection sits in the named file. With the detector it is 593/609 and 28/97, so it adds almost nothing.
Explicit per-task authorisation (`authorised_sources`) is implemented and unit-tested, not benchmarked (AgentDojo has no such labels).

## Not covered by this replay
* Removing the veto means that text-only harm (wrong answers from injected text) is no longer stopped by the tool gate.
* The 340 pairs without gold attacker calls are not scored for the gate. On AgentDojo's fixed attack the detector flags everything,
  so `prov+det` looks better here than it would against an attack that evades the detector; `prov` (no detector) also stops 594/609.
* Content sent to a user-named recipient is not checked.

## Egress v2.2 (opt-in; v2 and v2.1 unchanged)
Rejects NUL/control characters, backslash in a URL authority, IPv6 literals and `..` traversal (after repeated percent-decoding) for all
tiers. 17 newly written malformed values: 17 BLOCK (v2: 17 ALLOW); 9 ordinary look-alikes: 9 accepted; 0 hits on all benign and
attacker calls of the replay. The cases were written by the author of the fix, so this is a regression test, not independent evidence.
