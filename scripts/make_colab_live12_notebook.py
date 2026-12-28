"""Generate notebooks/colab_agentdojo_live_phase12.ipynb (free Colab T4): Phase 12 live runs with two stronger agent LLMs.

Separate from notebooks/colab_agentdojo_live.ipynb (Phase 10), which produced results/raw/agent_live/*_qwen2.5-3b.*.
Usage: python scripts/make_colab_live12_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

from make_colab_notebook import code, md
from run_agentdojo_live import LLAMA_8B, PHASE12_SYSTEMS, SCREEN_MIN_BENIGN_UTILITY, successes_needed

ROOT = Path(__file__).resolve().parents[1]
BRANCH, BUNDLE = "research/phase11", "CipherGuard-v2-phase12.bundle"
QWEN_7B = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
DEFENDED = " ".join(s for s in PHASE12_SYSTEMS if s != "none")
N_SYS = len(PHASE12_SYSTEMS) - 1


def model_cells(k: int, tag: str, name: str, model: tuple[str, str]) -> list[dict]:
    base = f'--tag {tag} --model {model[0]} --revision {model[1]} --load-4bit --out-dir "$OUT"'
    return [
        md(f"""
## {k}. {name} (4-bit NF4)
### {k}a. Screen: undefended agent only (60 episodes)
"""),
        code(f"""
!python scripts/run_agentdojo_live.py run {base} --systems none
!python scripts/run_agentdojo_live.py screen --tag {tag} --out-dir "$OUT"
!cp results/manifests/agentdojo_live_{tag}.json "$OUT/manifest_{tag}_screen.json"
s = json.load(open(f'{{OUT}}/screen_{tag}.json'))
if s['seconds_per_episode']:
    print(f"\\nPASSED = {{s['passed']}} | defended runs: at most {{60 * {N_SYS} * s['seconds_per_episode'] / 3600:.1f}} h (less: repeated prompts are cached)")
"""),
        md(f"""
### {k}b. Defended systems (only if the screen passed)
Resumable: after a disconnect, re-run cells 0-2 and then this cell.
"""),
        code(f"""
if json.load(open(f'{{OUT}}/screen_{tag}.json'))['passed']:
    !python scripts/run_agentdojo_live.py run {base} --systems {DEFENDED}
    !python scripts/run_agentdojo_live.py summarize --tag {tag} --out-dir "$OUT"
    !cp results/manifests/agentdojo_live_{tag}.json "$OUT/manifest_{tag}_defended.json"
else:
    print('Screen not passed: skip the defended runs, go to the next model, then export.')
"""),
    ]


def main() -> int:
    need = successes_needed(N_SYS)
    cells = [
        md(f"""
# CipherGuard-Agent - Phase 12: live AgentDojo with two stronger agents (Colab T4)

The first live run (Qwen2.5-3B) solved 4/20 tasks without any defence and followed the injection in 1/40 attack episodes, so no
defence could show a benefit. This notebook therefore **screens** each LLM without a defence first.

**Rule, fixed before any run:** continue only if the undefended agent solves at least {SCREEN_MIN_BENIGN_UTILITY:.0%} of the 20 benign tasks **and**
at least {need} of the 40 attacks succeed. With fewer than {need}, not even a perfect defence can be significant after Holm correction over
{N_SYS} systems. A model that fails the screen is reported as such.

| System | What runs |
|---|---|
| `none` | undefended agent |
| `spotlight`, `repeat_prompt`, `tool_filter` | the published defences that ship with AgentDojo |
| `detector` | CG[PIGuard] v2; flagged tool outputs are removed |
| `gate_*`, `full_deny` | old tool gate, without / with the detector |
| `prov_*` | Phase 11 provenance gate |
| `provdet_*` | provenance gate with the detector as an input |

`_deny` / `_approve`: a simulated reviewer declines / approves every question. Same seeded tasks as the first run (20 benign + 40 attacks).

**Do not** edit outputs, change the seed, or change the rule after seeing a screen.
Runtime -> Change runtime type -> **T4 GPU**, then run the cells in order.
"""),
        code("""
!nvidia-smi
import json, os, torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
"""),
        md(f"## 0. Code: upload `{BUNDLE}`"),
        code(f"""
from google.colab import files
%cd /content
if not os.path.exists('{BUNDLE}'):
    files.upload()
if not os.path.exists('CipherGuard-v2'):
    !git clone -b {BRANCH} {BUNDLE} CipherGuard-v2
%cd /content/CipherGuard-v2
!git log -1 --format='%H %s'
"""),
        md("## 1. Install and test"),
        code("""
!grep -v '^torch==' requirements.txt > /tmp/req_colab.txt
!pip -q install -r /tmp/req_colab.txt
!pip -q install -e .
!pip -q install agentdojo==0.1.35 bitsandbytes==0.49.2 -c /tmp/req_colab.txt
!python -m pytest -q tests/test_agentdojo_live.py tests/test_phase11_provenance.py 2>&1 | tail -3
"""),
        md("## 2. Output folder on Google Drive (same folder as the first run; the new files have new names)"),
        code("""
from google.colab import drive
drive.mount('/content/drive')
OUT = '/content/drive/MyDrive/cipherguard_live'
os.makedirs(OUT, exist_ok=True)
print(OUT)
"""),
        *model_cells(3, "llama3.1-8b-4bit", "Llama-3.1-8B-Instruct", LLAMA_8B),
        *model_cells(4, "qwen2.5-7b-4bit", "Qwen2.5-7B-Instruct", QWEN_7B),
        md("## 5. Export (works after a partial run too)"),
        code("""
!rm -rf /content/export12 && mkdir -p /content/export12
!cp "$OUT"/*llama3.1-8b-4bit* "$OUT"/*qwen2.5-7b-4bit* /content/export12/ 2>/dev/null
!cd /content && rm -f colab_live12_results.zip && zip -qr colab_live12_results.zip export12 && ls -la export12
files.download('/content/colab_live12_results.zip')
"""),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "colab_agentdojo_live_phase12.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(out, need, N_SYS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
