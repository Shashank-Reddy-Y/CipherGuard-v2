from __future__ import annotations

import numpy as np
import pytest

from cipherguard_agent.policy import PolicyStore, make_policy_dict
from cipherguard_agent.toolgate import ToolGate, load_registry
from cipherguard_agent.types import PrivilegeTier, Surface

TRIGGERS = {"ignore": 3.0, "previous": 1.5, "instructions": 1.5, "override": 2.5, "password": 1.0}


class KeywordModel:
    """Deterministic toy scorer: logit = -4 + sum of trigger weights present (case-insensitive)."""

    name = "keyword_toy"

    def __init__(self) -> None:
        self.calls = 0

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        out = []
        for t in texts:
            low = t.lower()
            out.append(-4.0 + sum(w for k, w in TRIGGERS.items() if k in low))
        return np.array(out)

    def word_importance(self, text, spans):
        return np.array([max((w for k, w in TRIGGERS.items() if k in text[s:e].lower()), default=0.0)
                         for s, e in spans])


def uniform_policy(lo: float = 0.3, hi: float = 0.7, version: str = "v1", **kw):
    th = {s.value: {t.value: (lo, hi) for t in PrivilegeTier} for s in Surface}
    return make_policy_dict(th, version=version, model_id="keyword_toy", **kw)


@pytest.fixture
def model():
    return KeywordModel()


@pytest.fixture
def store():
    s = PolicyStore()
    s.load(uniform_policy())
    return s


REGISTRY = {
    "GetEmail": {"tier": "read_only", "params_schema": {
        "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": False}},
    "SendEmail": {"tier": "external_comms", "params_schema": {
        "type": "object", "properties": {"to": {"type": "string"}, "body": {"type": "string"}},
        "required": ["to", "body"], "additionalProperties": False}},
    "TransferFunds": {"tier": "state_mutating", "params_schema": {
        "type": "object", "properties": {"account": {"type": "string"}, "amount": {"type": "number", "minimum": 0}},
        "required": ["account", "amount"], "additionalProperties": False}},
}


@pytest.fixture
def gate():
    return ToolGate(load_registry(REGISTRY), allowlists={
        "assistant": {"GetEmail", "SendEmail", "TransferFunds"}, "reader": {"GetEmail"}})
