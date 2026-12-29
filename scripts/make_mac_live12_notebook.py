"""Generate notebooks/mac_agentdojo_live_phase12.ipynb: the Phase 12 live runs on an Apple-silicon Mac (MLX, 4-bit).

Same seeded plan, systems and screen rule as the Colab notebook; new tags, because the quantisation differs.
Usage: python scripts/make_mac_live12_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

from make_colab_live12_notebook import DEFENDED, N_SYS, QWEN_7B
from make_colab_notebook import code, md
from run_agentdojo_live import LLAMA_8B, SCREEN_MIN_BENIGN_UTILITY, successes_needed

ROOT = Path(__file__).resolve().parents[1]


def model_cells(k: int, tag: str, name: str, model: tuple[str, str]) -> list[dict]:
    base = f"--tag {tag} --backend mlx --model {model[0]} --revision {model[1]}"
    return [
        md(f"""
## {k}. {name}
### {k}a. Screen: undefended agent only (60 episodes)
The first run downloads about 16 GB and converts it to 4-bit, which takes a while before the first episode appears.
"""),
        code(f"""
run("run {base} --systems none")
run("screen --tag {tag}")
keep_manifest("{tag}", "screen")
s = result("screen_{tag}.json")
if s["seconds_per_episode"]:
    print(f"PASSED = {{s['passed']}} | defended runs: at most {{60 * {N_SYS} * s['seconds_per_episode'] / 3600:.1f}} h "
          "(less: repeated prompts are cached)")
"""),
        md(f"""
### {k}b. Defended systems (runs only if the screen passed)
Resumable: finished episodes are skipped. After a restart, run section 0 again and then this cell.
"""),
        code(f"""
if result("screen_{tag}.json")["passed"]:
    run("run {base} --systems {DEFENDED}")
    run("summarize --tag {tag}")
    keep_manifest("{tag}", "defended")
else:
    print("Screen not passed: report it as it is and go to the next model.")
"""),
    ]


def main() -> int:
    need = successes_needed(N_SYS)
    cells = [
        md(f"""
# CipherGuard-Agent - Phase 12 live AgentDojo runs on a Mac (Apple silicon, MLX)

Before opening this notebook, run `bash scripts/setup_mac.sh` once. Keep the Mac plugged in with the lid open.

**Screen rule, fixed before any run:** the defended systems run only if the undefended agent solves at least
{SCREEN_MIN_BENIGN_UTILITY:.0%} of the 20 benign tasks **and** at least {need} of the 40 attacks succeed. A model that fails is reported as failed.

**Deviation from the Colab plan:** the weights are quantised with MLX 4-bit (affine), not bitsandbytes NF4. The tasks,
seed, systems, attack text and thresholds are the same. Results get their own tags (`*-mlx4`).

**Do not** edit outputs, change the seed, or change the rule after seeing a screen.
"""),
        md("## 0. Setup check (run this after every restart)"),
        code("""
import json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path.cwd() if (Path.cwd() / "scripts").is_dir() else Path.cwd().parent
OUT = ROOT / "results" / "raw" / "agent_live"
MANIFESTS = ROOT / "results" / "manifests"


def sh(*cmd):
    p = subprocess.Popen(list(cmd), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"command failed with exit code {p.returncode}")


def run(args):
    sh(sys.executable, "-u", "scripts/run_agentdojo_live.py", *args.split())


def result(name):
    return json.loads((OUT / name).read_text())


def keep_manifest(tag, stage):
    shutil.copy(MANIFESTS / f"agentdojo_live_{tag}.json", MANIFESTS / f"agentdojo_live_{tag}_{stage}.json")


ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 2**30
free = shutil.disk_usage(ROOT).free / 1e9
print(f"memory {ram:.0f} GB | free disk {free:.0f} GB | python {sys.version.split()[0]}")
assert ram >= 15.5, "These 7-8B models need a Mac with at least 16 GB of memory"
import mlx.core as mx
print("MLX device:", mx.default_device())
"""),
        md("## 1. Tests"),
        code("""
sh(sys.executable, "-m", "pytest", "-q", "tests/test_agentdojo_live.py", "tests/test_phase11_provenance.py")
"""),
        md("""
## 2. Pilot (not a result): Llama, 4 episodes
Checks that the model loads, calls tools, and that reusing the cache does not change the text. The first run downloads and converts.
"""),
        code(f"""
run("run --tag pilot-mlx --backend mlx --model {LLAMA_8B[0]} --revision {LLAMA_8B[1]} "
    "--systems none --suites banking --per-suite 2 --inj-per-task 1")
run("run --tag pilot-mlx-nocache --backend mlx --no-prefix-cache --model {LLAMA_8B[0]} --revision {LLAMA_8B[1]} "
    "--systems none --suites banking --per-suite 2 --inj-per-task 1")


def outputs(tag):
    return [json.loads(l)["completion"] for l in (OUT / f"completions_{{tag}}.jsonl").read_text().splitlines()]


a, b = outputs("pilot-mlx"), outputs("pilot-mlx-nocache")
print(f"identical outputs with and without the cache: {{sum(x == y for x, y in zip(a, b))}}/{{max(len(a), len(b))}}")
"""),
        *model_cells(3, "llama3.1-8b-mlx4", "Llama-3.1-8B-Instruct", LLAMA_8B),
        *model_cells(4, "qwen2.5-7b-mlx4", "Qwen2.5-7B-Instruct", QWEN_7B),
        md("## 5. Pack the results (works after a partial run too)"),
        code("""
import zipfile

files = sorted(f for f in [*OUT.glob("*mlx*"), *MANIFESTS.glob("agentdojo_live_*mlx*")])
with zipfile.ZipFile(ROOT / "mac_live12_results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f.relative_to(ROOT).as_posix())
print(len(files), "files ->", ROOT / "mac_live12_results.zip")
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "mac_agentdojo_live_phase12.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
