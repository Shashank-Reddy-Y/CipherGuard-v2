# CipherGuard-Agent Research Repo
- Greenfield academic research repo evaluating defensive LLM prompt-injection guardrails.
- Never fabricate metrics; every reported number must trace to `results/raw/`.
- Never use `reference/CipherGuard_Condensed.pdf` numbers or prose as experimental evidence.
- Keep Presidio PII routing completely decoupled from prompt-injection fusion.
- Run `pytest` after every module change; log exact hardware, seeds, and git SHA in `results/manifests/`.
