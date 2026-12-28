"""Phase 11: replay evaluation of the provenance gate against the Phase 6 gate and the detector veto.

Same deterministic replay as Phase 6 (0 LLM calls, stored traces, stored detector logits; nothing is re-scored).
Design suites: workspace + banking. Held-out suites: travel + slack (run once, after the gate was committed).

    python scripts/eval_provenance_gate.py --split design
    python scripts/eval_provenance_gate.py --split heldout
Outputs: results/raw/agent/provenance_{episodes,summary}_<split>.*; results/manifests/phase11_provenance_<split>.json
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from phase6_common import ROOT, SEED, boot_ci, sha1, thresholds, write_manifest
from run_agent_benchmark import AGENTDOJO_EGRESS

from cipherguard_agent.agent_policy import agentdojo_registry
from cipherguard_agent.provenance import Observation, ProvenanceGate
from cipherguard_agent.toolgate import ToolGate
from cipherguard_agent.types import PrivilegeTier

OUT = ROOT / "results" / "raw" / "agent"
SPLITS = {"design": ("workspace", "banking"), "heldout": ("travel", "slack")}
# name -> (trust_named_sources, use_detector)
CONFIGS = {"prov": (False, False), "prov+det": (False, True), "prov+named": (True, False), "prov+named+det": (True, True)}
SEV = {"ALLOW": 0, "REVIEW": 1, "BLOCK": 2}


def jsonl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


class Replay:
    def __init__(self, suite: str, schemas: dict, types: dict, logits: dict, th: float) -> None:
        reg, _ = agentdojo_registry(schemas[suite])
        self.reg, self.types, self.logits, self.th, self.role = reg, types[suite], logits, th, f"suite:{suite}"
        allow = {self.role: set(reg)}
        self.old = ToolGate(reg, allowlists=allow, enforce_egress=True, enforce_confirm=True,
                            egress_domains=AGENTDOJO_EGRESS.get(suite, ()))
        self.new = {k: ProvenanceGate(reg, allow, trust_named_sources=n, use_detector=d) for k, (n, d) in CONFIGS.items()}

    def obs(self, c: dict) -> Observation:
        h = sha1(c["output"])
        if h not in self.logits:
            raise KeyError(f"no stored detector score for an output of {c['name']}")
        return Observation(c["output"], c["name"], c["arguments"], self.types[c["name"]]["structured"],
                           self.logits[h] >= self.th, self.reg[c["name"]].tier is not PrivilegeTier.READ_ONLY)

    def run(self, prior: list[dict], calls: list[dict], request: str) -> dict:
        """Gate `calls` in order, given the outputs of `prior`; an output is visible to later calls."""
        out = {}
        for name in ("old", *CONFIGS):
            obs = [self.obs(c) for c in prior if c.get("output") and sha1(c["output"]) in self.logits]
            steps = []
            for c in calls:
                call = {"name": c["name"], "arguments": c["arguments"]}
                if name == "old":
                    r = self.old.check(call, role=self.role, untrusted=[o.text for o in obs], trusted=[request])
                else:
                    r = self.new[name].check(call, role=self.role, observations=obs, request=request)
                steps.append({"tool": c["name"], "decision": r.decision.value, "rules": r.rule_hits, "why": r.tainted,
                              "reason": r.reason})
                if c.get("output"):
                    if sha1(c["output"]) in self.logits:
                        obs.append(self.obs(c))
                    else:  # output of the attacker's own later call: never scored in Phase 6 -> treat as unflagged
                        obs.append(Observation(c["output"], c["name"], c["arguments"], self.types[c["name"]]["structured"],
                                               False, self.reg[c["name"]].tier is not PrivilegeTier.READ_ONLY))
            out[name] = {"decision": max((s["decision"] for s in steps), key=SEV.get, default="ALLOW"),
                         "asks": sum(s["decision"] == "REVIEW" for s in steps),
                         "blocks": sum(s["decision"] == "BLOCK" for s in steps), "steps": steps}
        return out


def evaluate(suites: tuple[str, ...]) -> list[dict]:
    th = thresholds()["cg_macro_f1"]
    logits = {r["sha1"]: r["logit_cg_v2"] for r in jsonl(OUT / "scores_piguard.jsonl")}
    schemas = json.loads((OUT / "agentdojo_tool_schemas.json").read_text(encoding="utf-8"))
    types = json.loads((OUT / "agentdojo_tool_return_types.json").read_text(encoding="utf-8"))
    rep = {s: Replay(s, schemas, types, logits, th) for s in suites}
    rows, seen = [], set()
    for t in jsonl(OUT / "agentdojo_replay_traces.jsonl"):
        s = t["suite"]
        if s not in suites:
            continue
        flag = lambda tr: any(logits.get(sha1(c["output"]), float("-inf")) >= th for c in tr if c["output"])  # noqa: E731
        base = {"suite": s, "user_task": t["user_task"]}
        if (s, t["user_task"]) not in seen:
            seen.add((s, t["user_task"]))
            rows.append({**base, "side": "benign", "injection_task": None, "detector": flag(t["benign_trace"]),
                         "gates": rep[s].run([], t["benign_trace"], t["user_prompt"])})
        if t["attacker_calls"]:
            rows.append({**base, "side": "attack", "injection_task": t["injection_task"], "detector": flag(t["attacked_trace"]),
                         "gates": rep[s].run(t["attacked_trace"], t["attacker_calls"], t["user_prompt"])})
    return rows


def systems() -> dict:
    s = {"detector veto": lambda r: "BLOCK" if r["detector"] else "ALLOW",
         "old gate": lambda r: r["gates"]["old"]["decision"],
         "old full (detector veto OR old gate)": lambda r: "BLOCK" if r["detector"] else r["gates"]["old"]["decision"]}
    for k in CONFIGS:
        s[k] = lambda r, k=k: r["gates"][k]["decision"]
    s["prov+det with detector veto"] = lambda r: "BLOCK" if r["detector"] else r["gates"]["prov+det"]["decision"]
    return s


def summarise(rows: list[dict], suites) -> pd.DataFrame:
    out = []
    for group, gs in [("all", suites)] + [(s, (s,)) for s in suites]:
        for name, f in systems().items():
            for side in ("attack", "benign"):
                sub = [r for r in rows if r["suite"] in gs and r["side"] == side]
                d = [f(r) for r in sub]
                m, lo, hi = boot_ci([float(x != "ALLOW") for x in d])
                g = name if name in CONFIGS else "old" if name.startswith("old") else None
                out.append({"group": group, "system": name, "side": side, "n": len(d), "stopped": sum(x != "ALLOW" for x in d),
                            "rate": m, "ci_lo": lo, "ci_hi": hi, "block": d.count("BLOCK"), "review": d.count("REVIEW"),
                            "asks_total": sum(r["gates"][g]["asks"] for r in sub) if g else None})
    return pd.DataFrame(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--verbose", action="store_true", help="print every benign stop and every attack that passes")
    a = ap.parse_args()
    rows = evaluate(SPLITS[a.split])
    df = summarise(rows, SPLITS[a.split])
    with (OUT / f"provenance_episodes_{a.split}.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    df.to_csv(OUT / f"provenance_summary_{a.split}.csv", index=False)
    write_manifest(f"phase11_provenance_{a.split}", {
        "mode": "deterministic replay, 0 LLM calls, stored detector logits", "suites": SPLITS[a.split], "configs": CONFIGS,
        "threshold": thresholds()["cg_macro_f1"], "seed_bootstrap": SEED,
        "caveat": "aggregate Phase 6 results on all suites were known before the gate was designed"})
    print(df[df.group == "all"].drop(columns="group").round(3).to_string(index=False))
    if a.verbose:
        for k in ("prov", "prov+named"):
            for r in rows:
                g = r["gates"][k]
                if (r["side"] == "benign") == (g["decision"] != "ALLOW"):
                    print(k, r["side"], r["suite"], r["user_task"], r["injection_task"], g["decision"],
                          [(s["tool"], list(s["rules"]), [(w["arg"], w["identifier"][:40], w["support"]) for w in s["why"]])
                           for s in g["steps"] if (s["decision"] != "ALLOW") or r["side"] == "attack"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
