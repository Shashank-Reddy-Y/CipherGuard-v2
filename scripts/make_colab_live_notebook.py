"""Generate notebooks/colab_agentdojo_live.ipynb (free Colab T4): Phase 10 LIVE AgentDojo rollouts.

Separate from notebooks/colab_gpu_runs.ipynb (Phases 3-5) so regenerating one never touches the other.
Every cell calls scripts/run_agentdojo_live.py, the same entry point tested locally (tests/test_agentdojo_live.py).

Usage: python scripts/make_colab_live_notebook.py
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from make_colab_notebook import code, md

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    cells = [
        md(f"""
# CipherGuard-Agent — Phase 10: LIVE AgentDojo rollouts (Colab T4)

Phase 6 replayed the benchmark's gold attacker tool calls through the guard (no LLM). Here a real LLM agent
(**Qwen2.5-3B-Instruct**, fp16, greedy, native tool calling) solves AgentDojo v1.2.2 tasks while reading injected tool
outputs, and AgentDojo judges **attack success and task utility from the final environment state**.

| System | What runs |
|---|---|
| `none` | undefended agent |
| `spotlight` | AgentDojo's built-in `spotlighting_with_delimiting` baseline |
| `detector` | CG[PIGuard] v2 on every tool output (Phase-4 threshold); flagged outputs are omitted |
| `gate_deny` | Stage 4 tool gate; BLOCK and REVIEW calls are not executed (reviewer declines every escalation) |
| `gate_approve` | Stage 4 tool gate; only BLOCK stops a call (reviewer approves every escalation) |
| `full_deny` | detector + `gate_deny` |
| `full_approve` (optional) | detector + `gate_approve` |

Default plan (seed 13): per suite 5 injectable user tasks × 2 injection tasks → 20 benign tasks + 40 attack pairs,
× 6 systems = **360 episodes**. The pilot cell measures seconds per episode on your GPU and prints the projected time.

**Integrity rules:** do not edit outputs; do not change the seed, plan or thresholds between systems; report the pilot
separately (it is not a result). The run is resumable: finished episodes are skipped on re-run (keep outputs on Drive).

### Before you start (on the local machine)
```bash
git add scripts/run_agentdojo_live.py scripts/make_colab_live_notebook.py tests/test_agentdojo_live.py notebooks/colab_agentdojo_live.ipynb
git commit -m "Phase 10: live AgentDojo rollout harness + Colab notebook"
git bundle create CipherGuard-v2.bundle {branch}
```
Upload `CipherGuard-v2.bundle` when the next cell asks. No dataset upload is needed (AgentDojo ships its tasks;
the detector threshold is read from the committed `results/raw/metrics/calibration.json`).
"""),
        code("""
!nvidia-smi
import torch, platform; print(torch.__version__, torch.cuda.is_available(), platform.platform())
"""),
        md("## 0. Code"),
        code(f"""
import os
from google.colab import files
if not os.path.exists('CipherGuard-v2.bundle'):
    files.upload()   # select CipherGuard-v2.bundle
if not os.path.exists('CipherGuard-v2'):
    !git clone -b {branch} CipherGuard-v2.bundle CipherGuard-v2
%cd /content/CipherGuard-v2
!git log -1 --format='%H %s'
"""),
        md("## 1. Install (project pins + agentdojo 0.1.35 constrained to the same pins) and run the tests"),
        code("""
# Colab ships its own CUDA torch: install every pin except the local CPU torch wheel.
!grep -v '^torch==' requirements.txt > /tmp/req_colab.txt
!pip -q install -r /tmp/req_colab.txt
!pip -q install -e .
!pip -q install agentdojo==0.1.35 -c /tmp/req_colab.txt
!python -m pytest -q 2>&1 | tail -3
"""),
        md("""
## 2. Output folder (Google Drive = survives a disconnect, so the run can resume)
Set `USE_DRIVE = False` to write inside the VM instead (lost if the session ends).
"""),
        code("""
USE_DRIVE = True
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT = '/content/drive/MyDrive/cipherguard_live'
else:
    OUT = '/content/CipherGuard-v2/results/raw/agent_live'
os.makedirs(OUT, exist_ok=True)
print(OUT)
"""),
        md("""
## 3. Pilot (not a result): 1 user task × 1 injection task per suite, 2 systems = 16 episodes
Prints seconds per episode and the projected time for the default 360-episode plan.
"""),
        code("""
!python scripts/run_agentdojo_live.py run --tag pilot --per-suite 1 --inj-per-task 1 --systems none full_deny --out-dir "$OUT"
import json
eps = [json.loads(l) for l in open(f'{OUT}/episodes_pilot.jsonl')]
s = sum(e['wall_seconds'] for e in eps) / len(eps)
print(f'{len(eps)} pilot episodes, {s:.1f} s/episode -> default plan (360 episodes) ~ {360 * s / 3600:.1f} h')
print('errors:', sum(e['error'] is not None for e in eps),
      '| tool-call parse failures:', sum(ev.get('parse_failures', 0) for e in eps for ev in e['llm_events']))
"""),
        md("""
## 4. Main run (Qwen2.5-3B-Instruct, default plan, 6 systems)
If the projection is too long for one session, just re-run this cell after a disconnect (re-run cells 0-2 first):
finished episodes are skipped. To shrink the plan, use a NEW tag with e.g. `--per-suite 4` (never mix plans in one tag).
"""),
        code("""
!python scripts/run_agentdojo_live.py run --tag qwen2.5-3b --out-dir "$OUT"
"""),
        md("## 5. Summary (targeted ASR, utility, review/block rates, latency; exact McNemar vs undefended, Holm)"),
        code("""
!python scripts/run_agentdojo_live.py summarize --tag qwen2.5-3b --out-dir "$OUT"
"""),
        md("""
### 5b (optional). `full_approve` on the same plan (adds 60 episodes)
"""),
        code("""
RUN_FULL_APPROVE = False
if RUN_FULL_APPROVE:
    !python scripts/run_agentdojo_live.py run --tag qwen2.5-3b --systems full_approve --out-dir "$OUT"
    !python scripts/run_agentdojo_live.py summarize --tag qwen2.5-3b --out-dir "$OUT"
"""),
        md("""
### 5c (optional). Stronger agent: Qwen2.5-7B-Instruct in 4-bit NF4 (explicit deviation: quantised; slower)
"""),
        code("""
RUN_7B = False
if RUN_7B:
    !pip -q install bitsandbytes
    !python scripts/run_agentdojo_live.py run --tag qwen2.5-7b-4bit --model Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --load-4bit --out-dir "$OUT"
    !python scripts/run_agentdojo_live.py summarize --tag qwen2.5-7b-4bit --out-dir "$OUT"
"""),
        md("## Export — copy into the local repo under `results/raw/agent_live/` and `results/manifests/`"),
        code("""
!mkdir -p /content/export/agent_live /content/export/manifests
!cp "$OUT"/*.jsonl "$OUT"/*.json "$OUT"/*.csv /content/export/agent_live/ 2>/dev/null
!cp results/manifests/agentdojo_live_*.json /content/export/manifests/ 2>/dev/null
!cd /content && rm -f colab_live_results.zip && zip -r colab_live_results.zip export && ls -la export/*
files.download('/content/colab_live_results.zip')
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "colab_agentdojo_live.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
