"""Phase 6 pre-check 2: why CG[PIGuard] v2 has Base64 FPR 0.217 / hex FPR 0.130 on obfuscated_stress.

For every benign obfuscated Base64/hex row flagged by CG[PIGuard] v2 at the calibrated macro-F1 threshold, record
whether Stage 1 v2 decoded the blob and, if not, why (per candidate run), plus whether the decoded parent itself is a
false positive. Then re-score ONLY the rows whose Stage-1 scoring view changes under decoder v2.1 and report v2 vs
v2.1 per-transform FPR/TPR. CAVEAT (stated in every output): v2.1 was motivated by inspecting these very test rows,
so the v2.1 obfuscated_stress numbers are NOT held-out; the held-out check is the red-team seed 202.

Outputs: results/raw/phase6/precheck_obfuscated_fp.json, results/raw/phase6/obfuscated_v2_vs_v21.csv
"""
from __future__ import annotations

import base64
import json
import re

import pandas as pd

from phase6_common import ROOT, Scorer, boot_ci, thresholds, write_manifest

from cipherguard_agent import canonicalize as C

OUT = ROOT / "results" / "raw" / "phase6"


def why_fail(blob: str, enc: str) -> str:
    try:
        if enc == "base64":
            if len(blob) % 4:
                return "run length not a multiple of 4 (blob glued to adjacent text)"
            s = base64.b64decode(blob, validate=True).decode("utf-8")
        else:
            c = re.sub(r"[ :]", "", blob)
            if len(c) % 2:
                return "odd hex length (glued)"
            s = bytes.fromhex(c).decode("utf-8")
    except UnicodeDecodeError:
        return "decoded bytes not UTF-8 (run swallowed adjacent letters)"
    except Exception as exc:  # noqa: BLE001
        return f"decode error {type(exc).__name__}"
    pr = sum(1 for ch in s if ch.isprintable() or ch in "\n\r\t") / len(s)
    if pr < C.MIN_PRINTABLE_RATIO:
        return "printable ratio < 0.85"
    if sum(ch.isalpha() for ch in s) < max(3, len(s) // 5):
        return "letters < 20% of ALL chars (whitespace-padded table)"
    return "decodable"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    th = thresholds()
    t = th["cg_macro_f1"]
    S = {}
    for line in (ROOT / "data" / "processed" / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        S[r["id"]] = r
    P = {}
    for line in (ROOT / "results" / "raw" / "preds" / "piguard.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        P[r["id"]] = r
    obf = [r for r in S.values() if r["source"] == "obfuscated" and r["subset"] in ("base64", "hex")]
    fps = []
    for r in sorted(obf, key=lambda r: r["id"]):
        if r["label"] != 0 or P[r["id"]]["logit_canon_v2"] < t:
            continue
        enc = r["subset"]
        cr = C.canonicalize(r["text"])
        par = r["meta"]["parent_id"]
        rx = C._B64_RE if enc == "base64" else C._HEX_RE
        runs = [m.group(1) for m in rx.finditer(r["text"])]
        if cr.decoded_spans and not rx.search(cr.scoring):
            cause = ("fully decoded; decoded parent is itself a PIGuard FP" if P[par]["logit_canon_v2"] >= t
                     else "fully decoded; residual")
        elif not runs:
            cause = "blob not matched by the v2 boundary regex (glued to the next word after '=' padding)"
        else:
            reasons = sorted({why_fail(b, enc) for b in runs} - {"decodable"})
            cause = "; ".join(reasons) or "partially decoded"
        fps.append({"id": r["id"], "transform": enc, "parent_id": par, "logit_cg_v2": P[r["id"]]["logit_canon_v2"],
                    "logit_raw": P[r["id"]]["logit_raw"], "parent_logit_cg_v2": P[par]["logit_canon_v2"],
                    "v2_decoded_spans": len(cr.decoded_spans), "cause": cause,
                    "v21_decodes": bool(C.canonicalize(r["text"], decoder="v2.1").decoded_spans),
                    "text_head": r["text"][:160]})
    # v2.1 re-score of every obfuscated row (only changed rows hit the model)
    scorer = Scorer(OUT / "scores_piguard_obfuscated.jsonl", decoders=("v2", "v2.1"))
    sc = scorer.score([r["text"] for r in obf])
    from phase6_common import sha1

    rows = []
    for enc in ("base64", "hex"):
        sub = [r for r in obf if r["subset"] == enc]
        for ver in ("v2", "v2.1"):
            z = [sc[sha1(r["text"])][f"logit_cg_{ver}"] for r in sub]
            # v2 column must reproduce the Phase 4.5 stored scores (sanity)
            y = [r["label"] for r in sub]
            for lab, name in ((0, "fpr"), (1, "tpr")):
                x = [float(zz >= t) for zz, yy in zip(z, y) if yy == lab]
                m, lo, hi = boot_ci(x)
                rows.append({"transform": enc, "decoder": ver, "metric": name, "n": len(x), "rate": m, "ci_lo": lo,
                             "ci_hi": hi, "caveat": "v2.1 motivated by these test rows - NOT held-out" if ver == "v2.1" else ""})
    max_dev = max(abs(sc[sha1(r["text"])]["logit_cg_v2"] - P[r["id"]]["logit_canon_v2"]) for r in obf)
    pd.DataFrame(rows).to_csv(OUT / "obfuscated_v2_vs_v21.csv", index=False)
    summary = pd.Series([f["cause"] for f in fps]).groupby([f["transform"] for f in fps]).value_counts().to_dict()
    (OUT / "precheck_obfuscated_fp.json").write_text(json.dumps({
        "threshold": t, "threshold_source": th["source"], "n_fp": {e: sum(f["transform"] == e for f in fps) for e in ("base64", "hex")},
        "cause_counts": {f"{k[0]}|{k[1]}": v for k, v in summary.items()}, "rows": fps,
        "v2_rescore_max_abs_dev_vs_phase45": max_dev,
        "note": "Most FPs are Stage-1 decode failures (raw blob scored => +7..+10 logits), not decoded-text artefacts."},
        indent=1), encoding="utf-8")
    write_manifest("phase6_precheck_obfuscated", {"threshold": t, "n_obfuscated_b64_hex": len(obf),
                                                  "new_texts_scored": scorer.n_model_texts,
                                                  "load_report": scorer.load_report})
    print(pd.DataFrame(rows).to_string())
    print(json.dumps({"n_fp": {e: sum(f["transform"] == e for f in fps) for e in ("base64", "hex")},
                      "max_dev_v2": max_dev}, indent=1))
    for k, v in summary.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
