# Blocked Items (hardware / access)

| Item | Status | Reason | Fallback |
|---|---|---|---|
| `meta-llama/Llama-Prompt-Guard-2-22M` (rev `11614a155199674a0a95e6602d6ab0417b790ed0`) | BLOCKED | HF repo `gated=manual`; no `HF_TOKEN` in env | `notebooks/colab_gpu_runs.ipynb` cell A (same harness: `run_eval.py score --models prompt_guard_2_22m`) |
| `meta-llama/Llama-Prompt-Guard-2-86M` (rev `a8ded8e697ce7c355e395a0df51f94adb4a2fd27`) | BLOCKED | same | notebook cell B |
| PISanitizer (optional stretch) | BLOCKED | Not a HF weights repo: GitHub codebase `github.com/sleeepeer/PISanitizer` (HEAD `bfb25af1ad0cd824a9301a7cd08371dde6850a75` on 2026-12-22) wrapping gated `meta-llama/Llama-3.1-8B-Instruct` (rev `0e9e39f249a16976918f6564b8830bc894c89659`, `gated=manual`); 8B fp16 ≈ 16 GB > T4 usable VRAM | notebook cell D (off by default): fetch pinned code for inspection only; not wired into the harness |
| Qwen2.5-1.5B-Instruct LLM judge | MOVED TO COLAB | measured 20.9 s/item (bf16, local CPU) ⇒ ~2 h for the 369-item subset; fp32 weights 5.75 GB vs ~5 GB free RAM | notebook cell C (same subset, seed 13). Local judge = Qwen2.5-0.5B-Instruct fp32 (1.26 s/item measured) |
| Qwen2.5-3B-Instruct LLM judge (rev `aa8e72537993ba99e69dfaafa59ed015b17504d1`) | MOVED TO COLAB (Phase 4.5) | 3B > local RAM headroom; added so the judge baseline is not a 0.5B strawman (0.5B AUROC ≈ 0.49 on overall_clean) | notebook cell C2 (fp16, same subset) |
| Downstream-verified sanitisation (Phase 5.4) with Qwen2.5-3B-Instruct / 7B-Instruct 4-bit | MOVED TO COLAB | ~600 generations + judge passes; CPU infeasible | notebook cells E / E2 on `results/raw/attribution/downstream_pairs.jsonl`; local Qwen2.5-0.5B run is a SMOKE TEST ONLY |
| PIGuard attribution on long BIPIA documents (Phase 5.1) | REDUCED n | measured 0.8–2.4 PIGuard evals/s on 250–520-token BIPIA texts ⇒ full 18-config budget grid ≈ 45 min/item on CPU | Pareto run on all 43 blocked deepset attacks + 4 fixed-seed BIPIA attacks (n stated in the manifest) |
| AgentDojo / InjecAgent **live LLM-agent rollouts** (Phase 6; status re-checked Phase 7, 2026-12-23) | BLOCKED (deliberately not wired locally) | no LLM API key; CPU-only; local 0.5B/1.5B tool-calling loops judged too brittle to be meaningful (would measure the model's tool-call formatting, not the guardrail) | Done instead: deterministic policy-gate REPLAY (`agentdojo==0.1.35` in `.venv_agentdojo`; 949 pairs, 0 LLM calls). Live rollouts (BU/UUA/targeted ASR by environment state, turn latency) need EITHER an API key (AgentDojo's built-in provider pipelines) OR a dedicated Colab tool-calling cell (not written). Optional later add-on, must not delay Phase 8: Qwen2.5-3B-Instruct fp16 (~6 GB weights) should fit a T4 (15 GB); Qwen2.5-7B-Instruct needs 4-bit/AWQ (~5 GB) on a T4 — sizes are weight-size estimates, not measured. Until then the paper must not report end-to-end ASR/utility |
| Any CUDA run | BLOCKED | Intel Iris Xe only, no CUDA | CPU locally; Colab T4 notebook |
| BIPIA `qa`, `abstract` | SKIPPED | require external source corpora not shipped in the repo | documented in DATASET_MANIFEST.md |

Not blocked (verified): `walledai/XSTest` is `gated=auto` and downloaded anonymously; protectai-v2,
PIGuard and Qwen2.5-0.5B/1.5B-Instruct download without a token.
