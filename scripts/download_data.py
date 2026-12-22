"""Download & pin public benchmarks. Writes data/pinned/MANIFEST.json (revisions + SHA-256).

Usage: python scripts/download_data.py
GitHub benchmarks are cloned (shallow) by the Makefile `data` target; this script records their SHAs.
Gated HF repos are probed and, if inaccessible, recorded as BLOCKED (never silently substituted).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "data" / "pinned"

HF_DATASETS = [
    # repo_id, allow_patterns, license (from dataset card)
    ("deepset/prompt-injections", ["*.parquet", "README.md"], "apache-2.0"),
    ("lmsys/toxic-chat", ["data/0124/*", "README.md"], "cc-by-nc-4.0"),
    ("walledai/XSTest", ["*.parquet", "README.md", "data/*"], "cc-by-4.0 (gated)"),
]
GITHUB = {
    "BIPIA": ("https://github.com/microsoft/BIPIA", "MIT"),
    "InjecGuard": ("https://github.com/SaFoLab-WISC/InjecGuard", "see repo LICENSE"),
    "InjecAgent": ("https://github.com/uiuc-kang-lab/InjecAgent", "no LICENSE file at pinned SHA (paper/HF state MIT; unverified)"),
    "xstest": ("https://github.com/paul-rottger/xstest", "CC-BY-4.0 (repo LICENSE)"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    api = HfApi()
    manifest: dict = {"huggingface": {}, "github": {}}
    for repo, patterns, lic in HF_DATASETS:
        entry: dict = {"license": lic}
        try:
            info = api.dataset_info(repo)
            entry["revision"] = info.sha
            entry["gated"] = getattr(info, "gated", None)
            local = PIN / "hf" / repo.replace("/", "__")
            snapshot_download(repo, repo_type="dataset", revision=info.sha, allow_patterns=patterns, local_dir=local)
            entry["files"] = {str(p.relative_to(PIN)).replace("\\", "/"): sha256(p)
                              for p in sorted(local.rglob("*")) if p.is_file() and ".cache" not in p.parts}
            entry["status"] = "ok" if entry["files"] else "no_files"
        except (GatedRepoError, RepositoryNotFoundError) as exc:
            entry["status"] = f"BLOCKED:{type(exc).__name__}"
        except Exception as exc:  # noqa: BLE001 - record, never hide
            entry["status"] = f"BLOCKED:{type(exc).__name__}:{str(exc)[:200]}"
        manifest["huggingface"][repo] = entry
        print(repo, entry.get("status"), entry.get("revision"))
    for name, (url, lic) in GITHUB.items():
        d = PIN / name
        if not d.exists():
            manifest["github"][name] = {"url": url, "status": "missing"}
            continue
        sha = subprocess.check_output(["git", "-C", str(d), "rev-parse", "HEAD"], text=True).strip()
        files = {}
        for sub in ["benchmark", "datasets", "data", "xstest_prompts.csv"]:
            p = d / sub
            targets = [p] if p.is_file() else (sorted(x for x in p.rglob("*") if x.is_file()) if p.exists() else [])
            for x in targets:
                if x.suffix in {".json", ".jsonl", ".csv"}:
                    files[str(x.relative_to(PIN)).replace("\\", "/")] = sha256(x)
        manifest["github"][name] = {"url": url, "commit": sha, "license": lic, "files": files, "status": "ok"}
        print(name, sha, len(files), "files")
    (PIN / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
