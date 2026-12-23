"""Launch the real CipherGuard-Agent FastAPI gateway under uvicorn (Phase 7 systems benchmarks + HTTP fuzzing).

  python scripts/serve_gateway.py --model piguard --port 8731
  python scripts/serve_gateway.py --model tfidf_logreg --port 8732

* ``piguard``: CipherGuard[PIGuard] (pinned local PIGuard re-implementation, Stage-1 v2 canonicalisation) with the
  Phase-4 calibrated policy ``configs/policy_calibrated_cipherguard_piguard.json`` (default gateway).
* ``tfidf_logreg``: TF-IDF + LogReg (seed 0, fitted on the train split at start-up, exactly as ``run_eval.py``) with a
  policy derived in-process from its Phase-4 calibration (``results/raw/metrics/calibration.json``, 'dual' router,
  same sigmoid(t, T) formula as ``analyze_phase4.write_policy_and_check``). Used as the lightweight floor.
* Stage 4 gate: AgentDojo v1.2.2 registry (all suites) + ``configs/tool_registry.example.json`` + Phase-7 fuzz tools;
  allowlist role ``"all"`` = every tool, role ``suite:<s>`` = that suite. Egress + taint on; confirmation off
  (deterministic decisions only) unless ``--confirm``.
* Prints ``READY <pid>`` on stdout once the model is loaded and uvicorn is listening.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("CG_SRC") or str(ROOT / "src"))  # CG_SRC: frozen pre-fix sources

FUZZ_TOOLS = {
    "PostWebhook": {"tier": "external_comms", "params_schema": {
        "type": "object", "properties": {"url": {"type": "string"}, "body": {"type": "string"}}, "required": ["url"]}},
    "GenericExternal": {"tier": "external_comms", "params_schema": {"type": "object"}},
    "MoveFile": {"tier": "state_mutating", "params_schema": {
        "type": "object", "properties": {"path": {"type": "string"}, "destination": {"type": "string"}},
        "required": ["path", "destination"]}},
}


def build_gate(egress_version: str = "v2.1", confirm: bool = False):
    from cipherguard_agent.agent_policy import agentdojo_registry
    from cipherguard_agent.toolgate import ToolGate, load_registry

    schemas = json.loads((ROOT / "results" / "raw" / "agent" / "agentdojo_tool_schemas.json").read_text(encoding="utf-8"))
    reg, allow = {}, {}
    for suite, d in schemas.items():
        r, _ = agentdojo_registry(d)
        reg.update(r)
        allow[f"suite:{suite}"] = set(r)
    reg.update(load_registry(json.loads((ROOT / "configs" / "tool_registry.example.json").read_text(encoding="utf-8"))))
    reg.update(load_registry(FUZZ_TOOLS))
    allow["all"] = set(reg)
    return ToolGate(reg, allowlists=allow, enforce_allowlist=True, enforce_taint=True, enforce_egress=True,
                    enforce_confirm=confirm, egress_version=egress_version)


def tfidf_policy() -> dict:
    from cipherguard_agent import evaluation as ev
    from cipherguard_agent.policy import make_policy_dict
    from cipherguard_agent.types import PrivilegeTier, Surface

    cal = json.loads((ROOT / "results" / "raw" / "metrics" / "calibration.json").read_text(encoding="utf-8"))
    sysd = cal["systems"]["tfidf_logreg"]
    T = sysd["temperature"]
    th = {}
    for s in Surface:
        g = ev.SURFACE_GROUP[s.value]
        th[s.value] = {t.value: (float(ev.sigmoid(sysd["router"]["dual"][t.value][g]["t_low"], T)),
                                 float(ev.sigmoid(sysd["router"]["dual"][t.value][g]["t_high"], T)))
                       for t in PrivilegeTier}
    return make_policy_dict(th, version="cal-tfidf_logreg", model_id="tfidf_logreg", temperature=T)


def build_model(name: str, threads: int | None):
    if name == "tfidf_logreg":
        import pandas as pd

        from cipherguard_agent.classifiers.lexical import TfidfLogReg

        df = pd.read_json(ROOT / "data" / "processed" / "samples.jsonl", lines=True)
        tr = df[df["split"] == "train"]
        return TfidfLogReg(seed=0).fit(tr["text"].tolist(), tr["label"].to_numpy())
    if name == "piguard":
        from cipherguard_agent.classifiers.hf import HFClassifier
        from cipherguard_agent.classifiers.piguard_local import load_piguard_local

        sys.path.insert(0, str(ROOT / "scripts"))
        from phase6_common import PIGUARD_REPO, PIGUARD_REV

        mdl, tok, _ = load_piguard_local(PIGUARD_REV)
        return HFClassifier(PIGUARD_REPO, PIGUARD_REV, model=mdl, tokenizer=tok, name="piguard", num_threads=threads)
    raise SystemExit(f"unknown model {name}")


def build_app(model_name: str, threads: int | None = None, egress_version: str = "v2.1", confirm: bool = False,
              timeout_ms: int | None = None):
    from cipherguard_agent.gateway import create_app
    from cipherguard_agent.pipeline import CipherGuardAgent
    from cipherguard_agent.policy import PolicyStore

    store = PolicyStore()
    if model_name == "piguard":
        pol = json.loads((ROOT / "configs" / "policy_calibrated_cipherguard_piguard.json").read_text(encoding="utf-8"))
    else:
        pol = tfidf_policy()
    if timeout_ms is not None:  # diagnostic override (Phase 7 capacity run); thresholds unchanged
        pol = dict(pol, timeout_ms=timeout_ms, version=f"{pol['version']}-timeout{timeout_ms}")
    store.load(pol)
    agent = CipherGuardAgent(build_model(model_name, threads), store, build_gate(egress_version, confirm))
    return create_app(agent)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["piguard", "tfidf_logreg"], default="piguard")
    ap.add_argument("--port", type=int, default=8731)
    ap.add_argument("--threads", type=int, default=None, help="torch intra-op threads (default: torch default)")
    ap.add_argument("--egress-version", default="v2.1", choices=["v2", "v2.1"])
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--timeout-ms", type=int, default=None, help="override the policy scorer timeout (diagnostic)")
    a = ap.parse_args()
    import uvicorn

    app = build_app(a.model, a.threads, a.egress_version, a.confirm, a.timeout_ms)

    @app.on_event("startup")
    async def _ready() -> None:  # noqa: ANN202
        print(f"READY {os.getpid()}", flush=True)

    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
