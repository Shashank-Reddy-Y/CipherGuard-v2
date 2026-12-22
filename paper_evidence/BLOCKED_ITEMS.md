# Blocked Items (hardware / access)

| Item | Status | Reason | Fallback |
|---|---|---|---|
| `meta-llama/Llama-Prompt-Guard-2-22M` (rev `11614a15…`) | BLOCKED | HF repo `gated=manual`; no `HF_TOKEN` in env | Colab cell in `notebooks/colab_gpu_runs.ipynb` (to be added in Phase 3) |
| `meta-llama/Llama-Prompt-Guard-2-86M` (rev `a8ded8e6…`) | BLOCKED | same | same |
| `sleeepeer/PISanitizer` | BLOCKED | HF model ID returns 404; needs GPU ≥ 16 GB VRAM (optional stretch) | Colab cell; locate the official release first |
| AgentDojo with API models | BLOCKED | no LLM API keys present | local Qwen tool-calling attempt or Colab cell (Phase 6) |
| Any CUDA run | BLOCKED | Intel Iris Xe only, no CUDA | CPU locally; Colab T4 notebook |
| BIPIA `qa`, `abstract` | SKIPPED | require external source corpora not shipped in the repo | documented in DATASET_MANIFEST.md |

Not blocked (verified): `walledai/XSTest` is `gated=auto` and downloaded anonymously; protectai-v2,
PIGuard and Qwen2.5-0.5B/1.5B-Instruct download without a token.
