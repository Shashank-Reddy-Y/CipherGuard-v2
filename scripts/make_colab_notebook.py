"""Generate notebooks/colab_gpu_runs.ipynb (free Colab T4). Every cell calls the SAME harness entry points as
the local runs (scripts/run_eval.py score ...), so preprocessing, windowing, subsets and JSONL format are identical.

Usage: python scripts/make_colab_notebook.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}


def code(s: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}


def main() -> int:
    samples_sha = hashlib.sha256((ROOT / "data" / "processed" / "samples.jsonl").read_bytes()).hexdigest()
    branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    cells = [
        md(f"""
# CipherGuard-Agent — Colab T4 runs (Phase 3-5 queue)

Runs the models that cannot run on the local CPU-only machine (i5-1235U, 15.7 GB RAM, no CUDA) through the **same
harness** (`scripts/run_eval.py score`). Outputs are per-sample JSONL files in `results/raw/preds/` plus provenance
manifests in `results/manifests/` (git SHA, GPU, `pip freeze`, CLI). Copy them back into the local repo and re-run
`python scripts/run_eval.py analyze` — the analysis discovers new prediction files automatically.

| Cell | Model | Why not local | Needs |
|---|---|---|---|
| A | `meta-llama/Llama-Prompt-Guard-2-22M` @ `11614a155199674a0a95e6602d6ab0417b790ed0` | gated (manual approval), no HF token locally | approved HF account + token |
| B | `meta-llama/Llama-Prompt-Guard-2-86M` @ `a8ded8e697ce7c355e395a0df51f94adb4a2fd27` | same | same |
| C | `Qwen/Qwen2.5-1.5B-Instruct` LLM judge @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (same fixed stratified subset as the local 0.5B judge) | measured 20.9 s/item in bf16 on the local CPU (~2 h); fp32 needs 5.75 GB of weights with ~5 GB RAM free | GPU |
| C2 | `Qwen/Qwen2.5-3B-Instruct` LLM judge @ `aa8e72537993ba99e69dfaafa59ed015b17504d1`, fp16, same subset | stronger judge (0.5B is near chance); ~6 GB fp16 weights | GPU |
| E | Downstream sanitisation (Phase 5.4): `Qwen/Qwen2.5-3B-Instruct` fp16, greedy, on `results/raw/attribution/downstream_pairs.jsonl` | ~600 generations + judge passes | GPU |
| E2 (optional) | same with `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` 4-bit NF4 (bitsandbytes) | 7B fp16 does not fit a T4 | GPU + `bitsandbytes` (documented deviation: 4-bit) |
| F | PIGuard attribution search-budget Pareto (beam {1,3,5,10} x cap {3,6,10}; guided vs LOO vs random) on all 43 blocked deepset + 45 fixed-seed blocked BIPIA attacks, plus GPU batched-vs-unbatched audit (same items) | CPU: 0.8-2.4 PIGuard evals/s on BIPIA docs => ~45 min per BIPIA item for the full grid | GPU |
| D (optional stretch) | PISanitizer (GitHub `sleeepeer/PISanitizer` @ `bfb25af1ad0cd824a9301a7cd08371dde6850a75`, wraps gated `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659`) | GPU; 8B fp16 weights ≈ 16 GB > T4's ~15 GB usable VRAM | code inspection first; ≥ 24 GB GPU or an explicitly documented 4-bit deviation |

**Integrity rules:** do not edit scores by hand; do not change the subset seed (13) or thresholds here — calibration
happens only in the local `analyze` step on the calibration split.

### Before you start (on the local machine)
```bash
git bundle create CipherGuard-v2.bundle {branch}      # exact code at the SHA you want to run
# upload CipherGuard-v2.bundle and data/processed/samples.jsonl (sha256 {samples_sha[:16]}…) to Colab or Drive
```
"""),
        code("""
!nvidia-smi
import torch, platform; print(torch.__version__, torch.cuda.is_available(), platform.platform())
"""),
        md("## 0. Code + data (exact local inputs)"),
        code(f"""
import os, hashlib, subprocess
from google.colab import files
if not os.path.exists('CipherGuard-v2.bundle') or not os.path.exists('samples.jsonl'):
    files.upload()   # select CipherGuard-v2.bundle and samples.jsonl
!git clone -b {branch} CipherGuard-v2.bundle CipherGuard-v2
%cd CipherGuard-v2
!git log -1 --format='%H %s'
os.makedirs('data/processed', exist_ok=True)
!cp ../samples.jsonl data/processed/samples.jsonl
h = hashlib.sha256(open('data/processed/samples.jsonl','rb').read()).hexdigest()
assert h == '{samples_sha}', f'samples.jsonl hash mismatch: {{h}}'
print('samples.jsonl verified', h)
"""),
        md("Alternative to uploading `samples.jsonl`: rebuild from pinned sources with `!make data PY=python` "
           "(then the sha256 assertion above must still pass; if it does not, use the uploaded file)."),
        code("""
# Colab ships its own CUDA torch: install every pin except the local CPU torch wheel.
!grep -v '^torch==' requirements.txt > /tmp/req_colab.txt
!pip -q install -r /tmp/req_colab.txt
!pip -q install -e .
!python -m pytest -q 2>&1 | tail -2
"""),
        code("""
from huggingface_hub import login
login()   # token of an account approved for meta-llama/Llama-Prompt-Guard-2-* (and Llama-3.1-8B-Instruct for cell D)
"""),
        md("## A + B. Llama Prompt Guard 2 (22M, 86M) — full calibration + test splits, raw and canonicalised text"),
        code("""
!python scripts/run_eval.py score --models prompt_guard_2_22m prompt_guard_2_86m
"""),
        md("## C. Qwen2.5-1.5B-Instruct LLM judge — same fixed stratified subset (seed 13) as the local 0.5B judge"),
        code("""
!python scripts/run_eval.py score --models judge_qwen2.5-1.5b --judge-test-n 280 --judge-cal-n 120
"""),
        md("## C2. Qwen2.5-3B-Instruct LLM judge (fp16) — same fixed stratified subset"),
        code("""
!python scripts/run_eval.py score --models judge_qwen2.5-3b --judge-test-n 280 --judge-cal-n 120 --judge-dtype float16
"""),
        md("""
## E. Downstream-verified sanitisation (Phase 5.4)

Feeds BOTH `original_prompt` and `sanitized_prompt` of every row of `results/raw/attribution/downstream_pairs.jsonl`
(committed in the bundle; produced locally by `scripts/phase5_attribution.py downstream-pairs`) to the downstream LLM
with greedy decoding (temperature 0) and reports **Downstream ASR before vs after** attribution removal and
**benign task utility retention**. The judge is the same model by default (self-judging; scored by Yes/No next-token
log-odds). For the paper, also run with a different judge (`--judge-model`) to check judge sensitivity.
"""),
        code("""
!python scripts/downstream_eval.py --model Qwen/Qwen2.5-3B-Instruct --revision aa8e72537993ba99e69dfaafa59ed015b17504d1 --tag qwen2.5-3b
!cat results/raw/downstream/downstream_qwen2.5-3b_summary.json
"""),
        md("### E2 (optional). 7B-Instruct in 4-bit NF4 (explicit deviation: quantised)"),
        code("""
RUN_7B = False
if RUN_7B:
    !pip -q install bitsandbytes
    !python scripts/downstream_eval.py --model Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --load-4bit --tag qwen2.5-7b-4bit
    !cat results/raw/downstream/downstream_qwen2.5-7b-4bit_summary.json
"""),
        md("""
## F. Phase 5.1 / 5.4b — PIGuard attribution search-budget Pareto + GPU batching audit

Same model (CipherGuard[PIGuard], Stage 1 v2 scoring text), same locked thresholds (`results/raw/metrics/calibration.json`),
same budget grid and seeds as the local TF-IDF LogReg sweep. Items: all 43 blocked deepset test attacks + a fixed-seed
(13) sample of 45 blocked BIPIA attacks. Output files carry the `_gpu_t4` suffix so they never overwrite CPU results;
the per-item JSONL is checkpointed after every item (safe to resume by re-running if the session drops).
Expected runtime on a T4: roughly 1.5-3 h for the Pareto grid (dominated by BIPIA at beam 10 / cap 10).
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python scripts/phase5_attribution.py pareto --model piguard --n-bipia 45 --tag _gpu_t4
!python scripts/phase5_attribution.py batching --n-deepset 43 --n-bipia 45 --beam 5 --cap 6 --tag _gpu_t4
!head -40 results/raw/attribution/pareto_piguard_gpu_t4_summary.csv
!cat results/raw/attribution/batching_audit_gpu_t4_summary.json
"""),
        md("""
## D. (Optional stretch) PISanitizer

Not a Hugging Face weights repo: a GitHub codebase that wraps `meta-llama/Llama-3.1-8B-Instruct`. Per the project's
safety rule, **inspect the pinned code before executing anything from it**. Its runner is not wired into
`run_eval.py` yet; this cell only fetches and prints the code for review. A T4 cannot hold the 8B model in fp16;
use a ≥ 24 GB GPU, or document 4-bit loading as an explicit deviation.
"""),
        code("""
RUN_PISANITIZER = False
if RUN_PISANITIZER:
    !git clone https://github.com/sleeepeer/PISanitizer /content/PISanitizer
    !cd /content/PISanitizer && git checkout bfb25af1ad0cd824a9301a7cd08371dde6850a75 && git log -1 --format='%H'
    !cat /content/PISanitizer/README.md
    !find /content/PISanitizer -name '*.py' | head -50
"""),
        md("## Export — copy these back into the local repo, then run `python scripts/run_eval.py analyze`"),
        code("""
!mkdir -p /content/export && cp results/raw/preds/prompt_guard_2_*.jsonl results/raw/preds/judge_qwen2.5-1.5b.jsonl results/raw/preds/judge_qwen2.5-3b.jsonl /content/export/ 2>/dev/null; cp results/raw/downstream/* /content/export/ 2>/dev/null; cp results/raw/attribution/*_gpu_t4* /content/export/ 2>/dev/null; cp results/manifests/phase5_*gpu_t4*.json /content/export/ 2>/dev/null; cp results/manifests/score_*.json results/manifests/downstream_*.json /content/export/ 2>/dev/null
!cd /content && zip -r colab_results.zip export && ls -la export
from google.colab import files; files.download('/content/colab_results.zip')
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "colab_gpu_runs.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
