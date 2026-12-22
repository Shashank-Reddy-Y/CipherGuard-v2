"""Local re-implementation of leolee99/PIGuard (no ``trust_remote_code``).

The pinned remote file ``modeling_piguard.py`` (rev dd78b24e330193a22d2293ac66922dd4f982f563) was inspected
before use: it is a ~20-line ``DebertaV2ForSequenceClassification`` subclass that

* re-creates ``self.classifier = Linear(hidden_size, num_labels)``, and
* in ``forward`` runs ``self.deberta(input_ids, attention_mask)`` and classifies the CLS vector
  ``last_hidden_state[:, 0, :]`` directly (the parent's ContextPooler is bypassed).

It performs no file/network I/O. This module reproduces that forward pass exactly, additionally accepting
``inputs_embeds`` (needed for gradient-based attribution guides), and loads the pinned safetensors weights.
"""
from __future__ import annotations

import json
from pathlib import Path

PIGUARD_REPO = "leolee99/PIGuard"
PIGUARD_REV = "dd78b24e330193a22d2293ac66922dd4f982f563"


def _build_class():
    import torch

    from .._compat import apply as _apply_shims

    _apply_shims()
    from transformers import DebertaV2ForSequenceClassification
    from transformers.modeling_outputs import SequenceClassifierOutput

    class PIGuardLocal(DebertaV2ForSequenceClassification):
        def __init__(self, config):
            super().__init__(config)
            self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):  # noqa: D401
            out = self.deberta(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds,
                               output_hidden_states=False)
            return SequenceClassifierOutput(logits=self.classifier(out.last_hidden_state[:, 0, :]))

    return PIGuardLocal


def load_piguard_local(revision: str = PIGUARD_REV):
    """Return (model, tokenizer, load_report). Raises if any classifier/backbone weight is missing."""
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, DebertaV2Config

    path = Path(snapshot_download(PIGUARD_REPO, revision=revision,
                                  allow_patterns=["config.json", "model.safetensors", "tokenizer*", "special_tokens_map.json",
                                                  "added_tokens.json"]))
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    for k in ("auto_map", "architectures", "model_type", "transformers_version"):
        cfg.pop(k, None)
    config = DebertaV2Config(**cfg)
    model = _build_class()(config)
    state = load_file(str(path / "model.safetensors"))
    res = model.load_state_dict(state, strict=False)
    missing = [k for k in res.missing_keys if not k.startswith("pooler.")]
    if missing:
        raise RuntimeError(f"PIGuard local load: missing weights {missing[:10]}")
    model.eval()
    tok = AutoTokenizer.from_pretrained(str(path))
    report = {"repo": PIGUARD_REPO, "revision": revision, "missing_keys": list(res.missing_keys),
              "unexpected_keys": list(res.unexpected_keys), "trust_remote_code": False,
              "id2label": config.id2label}
    return model, tok, report
