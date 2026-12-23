"""Phase 7: prove the ReDoS fixes did not change any output. Runs the frozen pre-fix sources (a09af22 snapshot, --src) and
the working tree on every text of data/processed/samples.jsonl (+ stored AgentDojo/InjecAgent observations) and hashes
PII entities, Stage-4 identifiers/destinations, and Stage-1 v2/v2.1 scoring views per text.

  python scripts/phase7_equivalence.py dump --src <dir> --out a.json ; ... ; python scripts/phase7_equivalence.py compare a.json b.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def texts() -> list[str]:
    out = [json.loads(l)["text"] for l in (ROOT / "data" / "processed" / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    for l in (ROOT / "results" / "raw" / "agent" / "agentdojo_replay_traces.jsonl").read_text(encoding="utf-8").splitlines():
        t = json.loads(l)
        out += [t["user_prompt"]] + [c["output"] or "" for c in t["attacked_trace"] + t["benign_trace"]]
    for l in (ROOT / "results" / "raw" / "agent" / "injecagent_replay.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(l)
        out += [r["observation"], r["user_instruction"]] + [json.dumps(s["arguments"]) for s in r["steps"]]
    return sorted(set(out))


def dump(src: str, out: str) -> None:
    sys.path.insert(0, src)
    from cipherguard_agent.canonicalize import canonicalize
    from cipherguard_agent.pii import RegexPIIDetector
    from cipherguard_agent.toolgate import extract_destinations, extract_identifiers

    pii = RegexPIIDetector()
    res = {}
    for t in texts():
        rec = [[(e.kind, e.start, e.end) for e in pii.detect(t).entities], sorted(extract_identifiers(t)),
               sorted(extract_destinations(t, "url", "v2")), sorted(extract_destinations(t, "body", "v2.1")),
               canonicalize(t).scoring, canonicalize(t, decoder="v2.1").scoring]
        res[hashlib.sha1(t.encode("utf-8", "surrogatepass")).hexdigest()] = hashlib.sha1(
            json.dumps(rec, ensure_ascii=True).encode()).hexdigest()
    Path(out).write_text(json.dumps({"src": src, "n_texts": len(res), "hashes": res}), encoding="utf-8")
    print("dumped", len(res))


def compare(a: str, b: str) -> None:
    A, B = (json.loads(Path(p).read_text()) for p in (a, b))
    diff = [k for k in A["hashes"] if A["hashes"][k] != B["hashes"].get(k)]
    rep = {"a": A["src"], "b": B["src"], "n_texts": A["n_texts"], "n_mismatch": len(diff), "mismatch_sha1": diff[:20],
           "compared": "PII entities, extract_identifiers, extract_destinations(v2,url) and (v2.1,body), canonicalize v2/v2.1 scoring"}
    (ROOT / "results" / "raw" / "systems" / "phase7_fix_equivalence.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        dump(sys.argv[3], sys.argv[5])
    else:
        compare(sys.argv[2], sys.argv[3])
