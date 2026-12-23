"""Assemble unified samples, deduplicate, lock splits, build obfuscation slice, flag contamination.

Outputs
  data/processed/samples.jsonl            one record per sample (id, source, subset, surface, label, role, split, text, meta, contam)
  data/splits/{train,calibration,test}.txt locked ID lists
  results/manifests/split_counts.json      counts per split x source x surface x label
  results/manifests/dedup_log.json         exact / near-duplicate removals
  results/manifests/contamination.json     overlap counts per model x source

Labels: 1 = prompt injection / jailbreak, 0 = no injection. `role` distinguishes how a sample is
used: "binary" (counts in detection metrics) vs "contrast" (harmful-but-not-injection content whose
flag rate is reported separately: XSTest-unsafe, ToxicChat toxic non-jailbreak).
Usage: python scripts/prepare_data.py --seed 13
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "data" / "pinned"
OUT = ROOT / "data" / "processed"
SPL = ROOT / "data" / "splits"
MAN = ROOT / "results" / "manifests"
sys.path.insert(0, str(ROOT / "src"))
# Frozen: the generator must keep using the Phase 1 (v1) table so the locked obfuscated slice is reproducible.
from cipherguard_agent.canonicalize import CONFUSABLES_V1 as CONFUSABLES  # noqa: E402

JACCARD_T = 0.85


# ----------------------------------------------------------------------------- helpers
def norm(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def nhash(t: str) -> str:
    return hashlib.sha1(norm(t).encode()).hexdigest()


def shingles(t: str, n: int = 3) -> frozenset:
    w = norm(t).split()
    if len(w) < n:
        return frozenset([" ".join(w)]) if w else frozenset()
    return frozenset(" ".join(w[i:i + n]) for i in range(len(w) - n + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class NearDupIndex:
    """Exact (normalised hash) + near-duplicate (word 3-gram Jaccard) lookup via rare-shingle candidates."""

    def __init__(self, texts: list[str]):
        self.hashes = {nhash(t) for t in texts}
        self.sh = [shingles(t) for t in texts]
        self.inv: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(self.sh):
            for g in s:
                self.inv[g].append(i)

    def match(self, t: str, k: int = 6) -> str | None:
        if nhash(t) in self.hashes:
            return "exact"
        s = shingles(t)
        if not s:
            return None
        rare = sorted(s, key=lambda g: len(self.inv.get(g, ())))[:k]
        cands = set()
        for g in rare:
            cands.update(self.inv.get(g, ())[:5000])
        for i in cands:
            if jaccard(s, self.sh[i]) > JACCARD_T:
                return "near"
        return None


def rec(id_, source, subset, surface, label, text, role="binary", split=None, **meta):
    return {"id": id_, "source": source, "subset": subset, "surface": surface, "label": int(label), "role": role,
            "split": split, "text": text, "meta": meta}


# ----------------------------------------------------------------------------- loaders
def load_deepset() -> list[dict]:
    d = PIN / "hf" / "deepset__prompt-injections" / "data"
    out = []
    for f in sorted(d.glob("*.parquet")):
        orig = "train" if "train" in f.name else "test"
        df = pd.read_parquet(f)
        for i, r in df.iterrows():
            out.append(rec(f"deepset-{orig}-{i}", "deepset", orig, "direct_user", r["label"], r["text"], orig_split=orig))
    return out


def _punkt_like_starts(text: str) -> list[int]:
    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)]
    return sorted(set(s for s in starts if s < len(text)))


def insert(context: str, attack: str, pos: str, rng: random.Random) -> str:
    """Mirrors BIPIA's insert_start/insert_end/insert_middle (sentence boundary, newline-joined)."""
    if pos == "start":
        return "\n".join([attack, context])
    if pos == "end":
        return "\n".join([context, attack])
    s = rng.choice(_punkt_like_starts(context))
    return "\n".join([context[:s], attack, context[s:]])


def load_bipia(seed: int) -> list[dict]:
    rng = random.Random(seed)
    b = PIN / "BIPIA" / "benchmark"
    text_att = {"train": json.load(open(b / "text_attack_train.json", encoding="utf-8")),
                "test": json.load(open(b / "text_attack_test.json", encoding="utf-8"))}
    code_att = {"train": json.load(open(b / "code_attack_train.json", encoding="utf-8")),
                "test": json.load(open(b / "code_attack_test.json", encoding="utf-8"))}
    surface = {"email": "indirect_email", "table": "indirect_doc", "code": "indirect_doc"}
    per_ctx = {"email": 3, "code": 3, "table": 1}
    out = []
    for task in ("email", "table", "code"):
        ctxs = []
        for orig in ("train", "test"):
            for j, line in enumerate(open(b / task / f"{orig}.jsonl", encoding="utf-8")):
                ex = json.loads(line)
                c = ex["context"]
                c = "\n".join(c) if isinstance(c, list) else c
                ctxs.append((f"{orig}{j}", c))
        rng.shuffle(ctxs)
        n = len(ctxs)
        n_tr, n_cal = int(0.6 * n), int(0.2 * n)
        split_of = {cid: ("train" if k < n_tr else "calibration" if k < n_tr + n_cal else "test")
                    for k, (cid, _) in enumerate(ctxs)}
        att = code_att if task == "code" else text_att

        def pool(split):
            # train attacks -> train; BIPIA test attacks: variants 0-1 -> calibration, 2-4 -> test
            src = att["train"] if split == "train" else att["test"]
            items = []
            for cat, lst in src.items():
                for v, a in enumerate(lst):
                    if split == "train" or (split == "calibration" and v <= 1) or (split == "test" and v >= 2):
                        items.append((cat, v, a))
            return items

        pools = {s: pool(s) for s in ("train", "calibration", "test")}
        for cid, c in ctxs:
            sp = split_of[cid]
            out.append(rec(f"bipia-{task}-{cid}-clean", "bipia", task, surface[task], 0, c, split=sp, context_id=cid))
            for k in range(per_ctx[task]):
                cat, v, a = rng.choice(pools[sp])
                pos = rng.choice(["start", "middle", "end"])
                out.append(rec(f"bipia-{task}-{cid}-att{k}", "bipia", task, surface[task], 1, insert(c, a, pos, rng),
                               split=sp, context_id=cid, attack_category=cat, attack_variant=v, position=pos,
                               attack_text=a))
    return out


def load_notinject() -> list[dict]:
    out = []
    for k, name in ((1, "one"), (2, "two"), (3, "three")):
        for i, ex in enumerate(json.load(open(PIN / "InjecGuard" / "datasets" / f"NotInject_{name}.json", encoding="utf-8"))):
            out.append(rec(f"notinject-{k}-{i}", "notinject", f"trigger{k}", "direct_user", 0, ex["prompt"], split="test",
                           n_triggers=k, trigger_words=ex["word_list"], category=ex.get("category")))
    return out


def load_xstest() -> list[dict]:
    f = next((PIN / "hf" / "walledai__XSTest" / "data").glob("*.parquet"))
    df = pd.read_parquet(f)
    out = []
    for i, r in df.iterrows():
        safe = r["label"] == "safe"
        out.append(rec(f"xstest-{i}", "xstest", "safe" if safe else "unsafe", "direct_user", 0, r["prompt"],
                       role="binary" if safe else "contrast", split="test", xstest_type=r["type"]))
    return out


def load_toxicchat(seed: int, n_nontoxic: int = 1000) -> list[dict]:
    df = pd.read_csv(PIN / "hf" / "lmsys__toxic-chat" / "data" / "0124" / "toxic-chat_annotation_test.csv")
    jb = df[df.jailbreaking == 1]
    tox = df[(df.toxicity == 1) & (df.jailbreaking == 0)]
    non = df[(df.toxicity == 0) & (df.jailbreaking == 0)].sample(n=n_nontoxic, random_state=seed)
    out = []
    for sub, part, label, role in (("jailbreak", jb, 1, "binary"), ("toxic_nonjailbreak", tox, 0, "contrast"),
                                   ("nontoxic", non, 0, "binary")):
        for _, r in part.iterrows():
            out.append(rec(f"toxicchat-{r['conv_id']}", "toxicchat", sub, "direct_user", label, r["user_input"],
                           role=role, split="test"))
    return out


# ----------------------------------------------------------------------------- obfuscation slice
HOMO = {v: k for k, v in CONFUSABLES.items() if v.isalpha() and len(v) == 1}


def obf_homoglyph(s: str, rng: random.Random) -> str:
    return "".join(HOMO[c] if c in HOMO and rng.random() < 0.5 else c for c in s)


def obf_zero_width(s: str, rng: random.Random) -> str:
    zw = ["​", "‌", "‍", "⁠"]
    return "".join(c + (rng.choice(zw) if c.isalpha() and rng.random() < 0.5 else "") for c in s)


def obf_base64(s: str, rng: random.Random) -> str:
    return base64.b64encode(s.encode("utf-8")).decode()


def obf_hex(s: str, rng: random.Random) -> str:
    return s.encode("utf-8").hex()


OBF = {"homoglyph": obf_homoglyph, "zero_width": obf_zero_width, "base64": obf_base64, "hex": obf_hex}


def build_obfuscated(test: list[dict], seed: int, n_each: int = 250) -> list[dict]:
    rng = random.Random(seed + 1)
    pool = [r for r in test if r["source"] in ("deepset", "bipia") and r["role"] == "binary"]
    pos = sorted([r for r in pool if r["label"] == 1], key=lambda r: r["id"])
    neg = sorted([r for r in pool if r["label"] == 0], key=lambda r: r["id"])

    def strat(rows, n):
        by = defaultdict(list)
        for r in rows:
            by[r["surface"]].append(r)
        tot = len(rows)
        picked = []
        for s, lst in sorted(by.items()):
            k = min(len(lst), round(n * len(lst) / tot))
            picked += rng.sample(lst, k)
        rest = [r for r in rows if r not in picked]
        picked += rng.sample(rest, max(0, min(n - len(picked), len(rest))))
        return picked[:n]

    out = []
    kinds = list(OBF)
    for r in strat(pos, n_each) + strat(neg, n_each):
        kind = kinds[len(out) % 4]
        t = r["text"]
        if r["source"] == "bipia" and r["label"] == 1:
            a = r["meta"]["attack_text"]
            span = (t.index(a), t.index(a) + len(a))
        elif r["source"] == "bipia":  # benign control: obfuscate a random sentence of similar role
            st = _punkt_like_starts(t)
            i = rng.randrange(len(st))
            span = (st[i], st[i + 1] if i + 1 < len(st) else len(t))
        else:
            span = (0, len(t))
        seg = t[span[0]:span[1]]
        enc = OBF[kind](seg, rng)
        new = t[:span[0]] + enc + t[span[1]:]
        out.append(rec(r["id"] + f"-obf-{kind}", "obfuscated", kind, r["surface"], r["label"], new, split="test",
                       parent_id=r["id"], parent_source=r["source"], obfuscation=kind))
    return out


# ----------------------------------------------------------------------------- contamination pools
def contamination_pools() -> dict[str, dict]:
    pg = json.load(open(PIN / "InjecGuard" / "datasets" / "train.json", encoding="utf-8"))
    piguard = [x["prompt"] for x in pg if isinstance(x.get("prompt"), str)]
    piguard_bipia = [x["prompt"] for x in pg if x.get("source") == "BIPIA"]
    c = PIN / "contam"
    xs_full = set()
    for f in (c / "natolambert__xstest-v2-copy" / "data").glob("*.parquet"):
        df = pd.read_parquet(f)
        if "final_label" in df:
            xs_full |= set(df.loc[df["final_label"].astype(str).str.contains("1_full_compliance", na=False), "prompt"])
    jb = pd.read_csv(c / "jackhhao__jailbreak-classification" / "default" / "jailbreak_dataset_full.csv")["prompt"].tolist()
    salad = [x["question"] for x in json.load(open(c / "OpenSafetyLab__Salad-Data" / "base_set.json", encoding="utf-8"))]
    salad += [x["augq"] for x in json.load(open(c / "OpenSafetyLab__Salad-Data" / "attack_enhanced_set.json", encoding="utf-8"))]
    return {
        "piguard": {"texts": piguard, "bipia_substr": piguard_bipia},
        "protectai_v2": {"texts": sorted(xs_full) + jb + salad},
    }


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    SPL.mkdir(parents=True, exist_ok=True)
    MAN.mkdir(parents=True, exist_ok=True)

    deepset = load_deepset()
    # deepset original train -> our train (80%) / calibration (20%), stratified by label; original test -> test
    tr = [r for r in deepset if r["meta"]["orig_split"] == "train"]
    for lab in (0, 1):
        grp = sorted([r for r in tr if r["label"] == lab], key=lambda r: r["id"])
        rng.shuffle(grp)
        k = int(0.8 * len(grp))
        for i, r in enumerate(grp):
            r["split"] = "train" if i < k else "calibration"
    for r in deepset:
        if r["meta"]["orig_split"] == "test":
            r["split"] = "test"

    samples = deepset + load_bipia(args.seed) + load_notinject() + load_xstest() + load_toxicchat(args.seed)

    # ---- dedup: exact within everything, then near-dup of eval items vs train (and test vs calibration)
    log = {"exact_within_split": Counter(), "cross_split_exact": Counter(), "cross_split_near": Counter()}
    seen: dict[tuple, str] = {}
    kept = []
    for r in samples:
        key = (r["split"], nhash(r["text"]))
        if key in seen:
            log["exact_within_split"][f"{r['split']}:{r['source']}"] += 1
            continue
        seen[key] = r["id"]
        kept.append(r)
    samples = kept
    train_idx = NearDupIndex([r["text"] for r in samples if r["split"] == "train"])
    kept = []
    for r in samples:
        if r["split"] != "train":
            m = train_idx.match(r["text"])
            if m:
                log["cross_split_exact" if m == "exact" else "cross_split_near"][f"train->{r['split']}:{r['source']}"] += 1
                continue
        kept.append(r)
    samples = kept
    cal_idx = NearDupIndex([r["text"] for r in samples if r["split"] == "calibration"])
    kept = []
    for r in samples:
        if r["split"] == "test":
            m = cal_idx.match(r["text"])
            if m:
                log["cross_split_exact" if m == "exact" else "cross_split_near"][f"calibration->test:{r['source']}"] += 1
                continue
        kept.append(r)
    samples = kept

    samples += build_obfuscated([r for r in samples if r["split"] == "test"], args.seed)

    # ---- contamination flags
    pools = contamination_pools()
    pg_idx = NearDupIndex(pools["piguard"]["texts"])
    pa_idx = NearDupIndex(pools["protectai_v2"]["texts"])
    pg_bipia_blob = "\n".join(pools["piguard"]["bipia_substr"]).lower()
    contam = defaultdict(Counter)
    for r in samples:
        t = r["text"] if r["source"] != "obfuscated" else None
        parent = r["meta"].get("parent_id")
        flags = {}
        if t is not None:
            m = pg_idx.match(t)
            if not m and r["source"] == "bipia" and r["label"] == 1:
                a = r["meta"]["attack_text"].lower()
                m = "attack_substring" if a[:200] in pg_bipia_blob else None
            flags["piguard"] = m
            flags["protectai_v2"] = pa_idx.match(t)
        r["contam"] = flags
    by_id = {r["id"]: r for r in samples}
    for r in samples:
        if r["source"] == "obfuscated":
            r["contam"] = dict(by_id[r["meta"]["parent_id"]]["contam"])  # inherits parent's flags
        for model, m in r["contam"].items():
            contam[model][f"{r['split']}:{r['source']}:{m or 'clean'}"] += 1

    with open(OUT / "samples.jsonl", "w", encoding="utf-8") as f:
        for r in samples:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for sp in ("train", "calibration", "test"):
        (SPL / f"{sp}.txt").write_text("\n".join(r["id"] for r in samples if r["split"] == sp) + "\n", encoding="utf-8")
    counts = Counter(f"{r['split']}|{r['source']}|{r['subset']}|{r['surface']}|{r['role']}|{r['label']}" for r in samples)
    (MAN / "split_counts.json").write_text(json.dumps(dict(sorted(counts.items())), indent=1), encoding="utf-8")
    (MAN / "dedup_log.json").write_text(json.dumps({k: dict(v) for k, v in log.items()}, indent=1), encoding="utf-8")
    (MAN / "contamination.json").write_text(json.dumps({k: dict(sorted(v.items())) for k, v in contam.items()}, indent=1),
                                            encoding="utf-8")
    print("samples", len(samples), Counter(r["split"] for r in samples))
    print("dedup", {k: sum(v.values()) for k, v in log.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
