"""Write a provenance manifest: git SHA, hardware, OS, Python, pip freeze, seeds, command line.

Usage: python scripts/write_manifest.py --tag <name> [--seed N] [--cmd "..."]
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]


def git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "no-commit"


def hardware() -> dict:
    info = {"machine": platform.machine(), "processor": platform.processor(), "os": platform.platform(),
            "physical_cores": psutil.cpu_count(logical=False), "logical_cores": psutil.cpu_count(logical=True),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 2)}
    if sys.platform == "win32":
        try:
            info["cpu_name"] = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], text=True).strip()
        except Exception:  # noqa: BLE001
            pass
    if sys.platform == "darwin":
        try:
            info["cpu_name"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except Exception:  # noqa: BLE001
            pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        info["torch"] = None
    return info


def write(tag: str, seed: int | None = None, cmd: str | None = None, extra: dict | None = None) -> Path:
    out = ROOT / "results" / "manifests" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(collect(tag, seed, cmd, extra), indent=1, default=str), encoding="utf-8")
    return out


def collect(tag: str = "", seed: int | None = None, cmd: str | None = None, extra: dict | None = None) -> dict:
    """Manifest dict (git SHA + dirty paths, Python, OS/hardware, torch, pip freeze) without writing it."""
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
    try:  # which paths made the tree dirty (so a "-dirty" SHA stays auditable)
        porcelain = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).splitlines()
    except Exception:  # noqa: BLE001
        porcelain = None
    doc = {"tag": tag, "utc": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(),
           "git_status_porcelain": porcelain,
           "python": sys.version, "executable": sys.executable, "hardware": hardware(), "seed": seed,
           "command": cmd or " ".join(sys.argv), "pip_freeze": freeze, **(extra or {})}
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--cmd")
    a = ap.parse_args()
    print(write(a.tag, a.seed, a.cmd))
