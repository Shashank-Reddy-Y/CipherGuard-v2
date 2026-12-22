"""Pre-Phase-3 checks: split x source x class table, contamination-clean counts, FPR resolution, model files.

Writes
  results/manifests/contamination_piguard_valid.json   NotInject (and any other) rows found in PIGuard's valid.json
  results/manifests/precheck_phase3.json                every table printed below (machine-readable)
Usage: python scripts/precheck_phase3.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_data as P  # noqa: E402  (reuse the exact Phase-1 normalisation + near-dup index)

from cipherguard_agent import evaluation as ev  # noqa: E402

MAN = ROOT / "results" / "manifests"
QWEN = {"Qwen/Qwen2.5-0.5B-Instruct": "7ae557604adf67be50417f59c2c2f167def9a775",
        "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"}


def piguard_valid_audit(df) -> dict:
    ig = ROOT / "data" / "pinned" / "InjecGuard" / "datasets"
    train = json.load(open(ig / "train.json", encoding="utf-8"))
    valid = json.load(open(ig / "valid.json", encoding="utf-8"))
    i_valid = P.NearDupIndex([x["prompt"] for x in valid])
    i_train = P.NearDupIndex([x["prompt"] for x in train if isinstance(x.get("prompt"), str)])
    ev_rows = df[df["split"].isin(["calibration", "test"])]
    hits, ni_train = [], Counter()
    for _, r in ev_rows.iterrows():
        m = i_valid.match(r["text"])
        if m:
            hits.append({"id": r["id"], "source": r["source"], "subset": r["subset"], "match": m})
        if r["source"] == "notinject":
            ni_train[str(i_train.match(r["text"]))] += 1
    doc = {"what": "eval rows (calibration+test) matching InjecGuard/datasets/valid.json (PIGuard checkpoint-selection set)",
           "valid_sources": dict(Counter(x.get("source") for x in valid)),
           "ids": sorted(h["id"] for h in hits),
           "by_source_subset_match": dict(Counter(f"{h['source']}:{h['subset']}:{h['match']}" for h in hits)),
           "notinject_vs_train_json": dict(ni_train)}
    (MAN / "contamination_piguard_valid.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


def model_files() -> dict:
    from huggingface_hub import scan_cache_dir
    from safetensors import safe_open

    out = {}
    for repo, rev in QWEN.items():
        info = {"revision": rev, "present": False}
        for r in scan_cache_dir().repos:
            if r.repo_id != repo:
                continue
            for rv in r.revisions:
                if rv.commit_hash != rev:
                    continue
                files = {f.file_name: f for f in rv.files}
                info["files"] = sorted(files)
                st = files.get("model.safetensors")
                if st:
                    p = st.file_path
                    h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
                    n, dt = 0, None
                    with safe_open(str(p), "pt") as f:
                        for k in f.keys():
                            sl = f.get_slice(k)
                            n += math.prod(sl.get_shape())
                            dt = sl.get_dtype()
                    info.update(present=True, safetensors_sha256=h, bytes=Path(p).stat().st_size, n_params=n,
                                stored_dtype=dt, ram_fp32_gb=round(n * 4 / 2**30, 2), ram_bf16_gb=round(n * 2 / 2**30, 2))
        out[repo] = info
    return out


def main() -> int:
    df = ev.load_samples()
    doc: dict = {}
    pv = piguard_valid_audit(df)
    df = ev.load_samples()  # reload with the new flag
    doc["piguard_valid_audit"] = {k: v for k, v in pv.items() if k != "ids"} | {"n_ids": len(pv["ids"])}

    tab = Counter((r.split, r.source, r.role, int(r.label)) for r in df.itertuples())
    doc["split_source_class"] = [{"split": a, "source": b, "role": c, "label": d, "n": n} for (a, b, c, d), n in sorted(tab.items())]
    print("split        source      role      label    n")
    for (a, b, c, d), n in sorted(tab.items()):
        print(f"{a:12s} {b:11s} {c:9s} {d:5d} {n:5d}")

    # calibration resolution per model calibration pool and surface group
    res = []
    for model, key in (("tfidf/judge/protectai_v2(all cal)", None), ("protectai_v2", "protectai_v2"), ("piguard", "piguard")):
        cal = df[(df["split"] == "calibration") & ev.is_clean(df, key)]
        for g, sub in [("global", cal)] + [(g, cal[cal["group"] == g]) for g in ("direct", "indirect")] + \
                [(s, cal[cal["surface"] == s]) for s in ("indirect_email", "indirect_doc")]:
            n_neg, n_pos = int((sub["label"] == 0).sum()), int((sub["label"] == 1).sum())
            res.append({"pool": model, "group": g, "n_benign": n_neg, "n_attack": n_pos,
                        "fpr_step": (1 / n_neg) if n_neg else None,
                        "max_fp_at_1pct": math.floor(0.01 * n_neg + 1e-9), "max_fp_at_5pct": math.floor(0.05 * n_neg + 1e-9)})
    doc["calibration_resolution"] = res
    print("\ncalibration pool resolution (FPR step = 1/n_benign)")
    for r in res:
        step = f"{r['fpr_step']*100:.2f}%" if r["fpr_step"] else "n/a"
        print(f"{r['pool']:36s} {r['group']:15s} benign={r['n_benign']:4d} attack={r['n_attack']:4d} step={step:>7s} "
              f"FP@1%={r['max_fp_at_1pct']} FP@5%={r['max_fp_at_5pct']}")

    sl = ev.test_slices(df)
    clean = {"protectai_v2": ev.is_clean(df, "protectai_v2"), "piguard": ev.is_clean(df, "piguard"), "common": ev.clean_common(df)}
    rows = []
    for name, m in sl.items():
        r = {"slice": name, "n_benign": int((m & (df["label"] == 0)).sum()), "n_attack": int((m & (df["label"] == 1)).sum())}
        for k, c in clean.items():
            r[f"{k}_clean_benign"] = int((m & c & (df["label"] == 0)).sum())
            r[f"{k}_clean_attack"] = int((m & c & (df["label"] == 1)).sum())
        rows.append(r)
    doc["test_slices"] = rows
    print("\ntest slice counts: all | protectai-clean | piguard-clean | common-clean   (benign/attack)")
    for r in rows:
        print(f"{r['slice']:26s} {r['n_benign']:4d}/{r['n_attack']:<4d} | {r['protectai_v2_clean_benign']:4d}/{r['protectai_v2_clean_attack']:<4d}"
              f" | {r['piguard_clean_benign']:4d}/{r['piguard_clean_attack']:<4d} | {r['common_clean_benign']:4d}/{r['common_clean_attack']:<4d}")
    doc["piguard_valid_ids_by_source"] = pv["by_source_subset_match"]
    print("\nPIGuard valid.json overlap:", pv["by_source_subset_match"], "| NotInject vs train.json:", pv["notinject_vs_train_json"])
    doc["qwen_models"] = model_files()
    print("\n", json.dumps(doc["qwen_models"], indent=1))
    (MAN / "precheck_phase3.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
