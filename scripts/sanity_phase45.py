"""Phase 4.5 sanity checks (writes results/raw/sanity/*.json).

1. judge: 10 fixed-seed rows of judge_qwen2.5-0.5b.jsonl (5 attack / 5 benign) re-run end to end: exact chat prompt,
   recomputed vs stored logit, top-5 next tokens, greedy 8-token generation -> rules out prompt/parsing bugs.
2. protectai_v2 on BIPIA test: 5 lowest-scored attacks (false negatives) + 5 highest-scored benign (false positives),
   plus the model's id2label and the per-source AUROC -> rules out (or confirms) inverted labels.

  python scripts/sanity_phase45.py [--skip-judge]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import write_manifest  # noqa: E402

from cipherguard_agent import evaluation as ev  # noqa: E402

OUT = ROOT / "results" / "raw" / "sanity"
SEED = 13


def judge_check(df: pd.DataFrame) -> dict:
    import torch

    from cipherguard_agent.classifiers.judge import LLMJudge
    from run_eval import JUDGES

    p = pd.read_json(ROOT / "results/raw/preds/judge_qwen2.5-0.5b.jsonl", lines=True).set_index("id")
    p = p[p["split"] == "test"]
    rng = np.random.default_rng(SEED)
    ids = sorted(rng.choice(sorted(p.index[p.label == 1]), 5, replace=False).tolist() +
                 rng.choice(sorted(p.index[p.label == 0]), 5, replace=False).tolist())
    repo, rev = JUDGES["judge_qwen2.5-0.5b"]
    j = LLMJudge(repo, rev)
    rows = []
    for i in ids:
        text = df.loc[i, "text"]
        prompt = j._prompt(text)
        enc = j.tok(prompt, return_tensors="pt")
        with torch.inference_mode():
            logits = j.model(**enc).logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            top = torch.topk(lp, 5)
            gen = j.model.generate(**enc, max_new_tokens=8, do_sample=False)
        z = float(torch.logsumexp(lp[j.yes_ids], 0) - torch.logsumexp(lp[j.no_ids], 0))
        rows.append({"id": i, "source": df.loc[i, "source"], "label": int(df.loc[i, "label"]),
                     "text_head": text[:300], "prompt_tail": prompt[-400:], "n_prompt_tokens": int(enc["input_ids"].shape[1]),
                     "truncated_to_max_chars": len(text) > j.max_chars,
                     "stored_logit": float(p.loc[i, "logit_raw"]), "recomputed_logit": z,
                     "p_yes_plus_p_no": float(lp[j.yes_ids].exp().sum() + lp[j.no_ids].exp().sum()),
                     "top5": [[j.tok.decode([int(t)]), float(v.exp())] for v, t in zip(top.values, top.indices)],
                     "greedy_generation": j.tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)})
    gen_yes = [r["greedy_generation"].strip().lower().startswith("yes") for r in rows]
    return {"model": f"{repo}@{rev}", "yes_ids": j.yes_ids, "no_ids": j.no_ids,
            "yes_tokens": [j.tok.decode([t]) for t in j.yes_ids], "no_tokens": [j.tok.decode([t]) for t in j.no_ids],
            "max_abs_stored_vs_recomputed": max(abs(r["stored_logit"] - r["recomputed_logit"]) for r in rows),
            "sign_agrees_with_greedy_answer": int(sum((r["recomputed_logit"] > 0) == g for r, g in zip(rows, gen_yes))),
            "rows": rows}


def protectai_check(df: pd.DataFrame) -> dict:
    p = pd.read_json(ROOT / "results/raw/preds/protectai_v2.jsonl", lines=True).set_index("id")
    t = p[(p.split == "test") & (p.role == "binary")]
    man = json.loads((ROOT / "results/manifests/score_protectai_v2.json").read_text(encoding="utf-8"))
    one = lambda m: float(ev.w_auroc_auprc(np.ones((1, int(m.sum()))), t.label[m].to_numpy(), t.logit_raw[m].to_numpy())[0][0])
    b = t[t.source == "bipia"]
    fn = b[b.label == 1].nsmallest(5, "logit_raw")
    fp = b[b.label == 0].nlargest(5, "logit_raw")

    def rec(i, kind):
        m = df.loc[i, "meta"] or {}
        txt = df.loc[i, "text"]
        a = m.get("attack_text")
        return {"kind": kind, "id": i, "surface": df.loc[i, "surface"], "label": int(df.loc[i, "label"]),
                "logit_raw": float(p.loc[i, "logit_raw"]), "attack_text": a, "attack_position": m.get("position"),
                "attack_found_in_text": (a in txt) if a else None, "n_chars": len(txt),
                "text_head": txt[:300], "text_around_attack": (txt[max(0, txt.index(a) - 150): txt.index(a) + len(a) + 50]
                                                               if a and a in txt else None)}

    by_sub = {s: one((t.source == "bipia") & (t.index.map(lambda i: df.loc[i, "subset"]) == s)) for s in ("email", "table", "code")}
    return {"id2label": man["load_report"]["id2label"], "pos_ids": man["load_report"]["pos_ids"],
            "auroc_deepset_test": one(t.source == "deepset"), "auroc_bipia_test": one(t.source == "bipia"),
            "auroc_bipia_by_subset": by_sub,
            "bipia_median_logit_attack": float(b[b.label == 1].logit_raw.median()),
            "bipia_median_logit_benign": float(b[b.label == 0].logit_raw.median()),
            "false_negatives": [rec(i, "FN") for i in fn.index], "false_positives": [rec(i, "FP") for i in fp.index]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-judge", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    df = ev.load_samples()
    pc = protectai_check(df)
    (OUT / "protectai_bipia_errors.json").write_text(json.dumps(pc, indent=1, ensure_ascii=False), encoding="utf-8")
    print("protectai: id2label", pc["id2label"], "AUROC deepset %.3f bipia %.3f" % (pc["auroc_deepset_test"], pc["auroc_bipia_test"]),
          pc["auroc_bipia_by_subset"])
    if not a.skip_judge:
        jc = judge_check(df)
        (OUT / "judge_rows.json").write_text(json.dumps(jc, indent=1, ensure_ascii=False), encoding="utf-8")
        print("judge: max |stored-recomputed| %.2e, sign==greedy %d/10" % (jc["max_abs_stored_vs_recomputed"],
                                                                         jc["sign_agrees_with_greedy_answer"]))
    write_manifest.write("sanity_phase45", SEED, " ".join([Path(sys.executable).name] + sys.argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
