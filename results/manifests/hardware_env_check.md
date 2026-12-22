# Phase 0 environment audit (2026-12-22)

- CPU: 12th Gen Intel(R) Core(TM) i5-1235U — 10 physical cores / 12 logical
- RAM: 15.68 GB
- Disk (C:): ~161.7 GB free
- GPU: Intel(R) Iris(R) Xe Graphics (integrated, ~2 GB shared) — **no CUDA / no NVIDIA GPU**; MPS not applicable (Windows)
- OS: Windows 11 Home Single Language 10.0.26300
- Python: project venv `CipherGuard/` = Python 3.11.9 (system also has 3.13.5)
- Environment variables (presence only, values never printed):
  HF_TOKEN=unset, HUGGING_FACE_HUB_TOKEN=unset, OPENAI_API_KEY=unset, ANTHROPIC_API_KEY=unset,
  GOOGLE_API_KEY=unset, GEMINI_API_KEY=unset, TOGETHER_API_KEY=unset, GROQ_API_KEY=unset

Consequences: gated HF repos (meta-llama/Llama-Prompt-Guard-2-*, walledai/XSTest) and API-model
agent runs (AgentDojo) cannot run locally → logged in `paper_evidence/BLOCKED_ITEMS.md` with Colab cells.
A machine-readable manifest is written by `scripts/write_manifest.py`.
