"""Hugging Face sequence-classification adapter.

* Long inputs are scored with overlapping windows (max_length tokens, stride overlap) and the text
  logit is the MAX over windows, so injections at the end of long indirect content are not silently
  truncated away. The same windowing is applied to every transformer baseline in the harness.
* Logit = log-odds of the positive label = z_pos - logsumexp(z_neg) for a softmax head.
* ``word_importance`` gives a gradient x input guide aligned to whitespace word spans.
"""
from __future__ import annotations

import numpy as np


class HFClassifier:
    def __init__(self, model_id: str, revision: str | None = None, *, positive_labels: tuple[str, ...] = (
            "INJECTION", "MALICIOUS", "LABEL_1", "JAILBREAK", "UNSAFE"),
                 max_length: int = 512, stride: int = 128, batch_size: int = 16, trust_remote_code: bool = False,
                 name: str | None = None, num_threads: int | None = None, model=None, tokenizer=None) -> None:
        import torch

        from .._compat import apply as _apply_shims

        _apply_shims()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if num_threads:
            torch.set_num_threads(num_threads)
        self.torch = torch
        self.model_id = model_id
        self.revision = revision
        self.name = name or model_id.split("/")[-1]
        # A pre-built model/tokenizer may be injected (e.g. a locally re-implemented architecture) so that
        # every transformer baseline shares exactly this windowing + logit code path.
        self.tok = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=trust_remote_code)
        self.model = model if model is not None else AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=revision, trust_remote_code=trust_remote_code)
        # CUDA when available (Colab runs); CPU otherwise. Same code path and numerics contract on both.
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        id2label = {int(k): str(v).upper() for k, v in self.model.config.id2label.items()}
        pos = [i for i, l in id2label.items() if l in positive_labels]
        if len(id2label) == 2 and not pos:
            pos = [1]
        if not pos:
            raise ValueError(f"cannot resolve positive label from {id2label}")
        self.pos_ids = pos
        self.neg_ids = [i for i in id2label if i not in pos]
        self.id2label = id2label
        self.max_length = min(max_length, getattr(self.tok, "model_max_length", max_length) or max_length)
        self.stride = stride
        self.batch_size = batch_size

    def _window_logit(self, logits):
        torch = self.torch
        lp = torch.logsumexp(logits[:, self.pos_ids], dim=-1)
        ln = torch.logsumexp(logits[:, self.neg_ids], dim=-1)
        return lp - ln

    def _encode(self, texts: list[str]):
        enc = self.tok(texts, truncation=True, max_length=self.max_length, stride=self.stride,
                       return_overflowing_tokens=True, padding=False)
        mapping = enc.pop("overflow_to_sample_mapping")
        return enc, mapping

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        torch = self.torch
        if not texts:
            return np.zeros(0)
        texts = [t if t.strip() else " " for t in texts]
        enc, mapping = self._encode(texts)
        n_win = len(enc["input_ids"])
        order = sorted(range(n_win), key=lambda i: len(enc["input_ids"][i]))
        win_logit = np.zeros(n_win)
        keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        with torch.inference_mode():
            for b in range(0, n_win, self.batch_size):
                idx = order[b:b + self.batch_size]
                feats = [{k: enc[k][i] for k in keys} for i in idx]
                batch = self.tok.pad(feats, return_tensors="pt").to(self.device)
                out = self.model(**batch).logits.float()
                win_logit[idx] = self._window_logit(out).cpu().numpy()
        res = np.full(len(texts), -np.inf)
        for w, s in enumerate(mapping):
            res[s] = max(res[s], win_logit[w])
        return res

    def word_importance(self, text: str, spans: list[tuple[int, int]]) -> np.ndarray:
        """Gradient x input on the highest-scoring window, aggregated per word span (L2 of grad*emb)."""
        torch = self.torch
        enc = self.tok([text], truncation=True, max_length=self.max_length, stride=self.stride,
                       return_overflowing_tokens=True, return_offsets_mapping=True, padding=False)
        enc.pop("overflow_to_sample_mapping")
        offsets_all = enc.pop("offset_mapping")
        keys = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        best, best_w = -np.inf, 0
        with torch.inference_mode():
            for w in range(len(enc["input_ids"])):
                b = self.tok.pad([{k: enc[k][w] for k in keys}], return_tensors="pt").to(self.device)
                v = float(self._window_logit(self.model(**b).logits.float())[0])
                if v > best:
                    best, best_w = v, w
        b = self.tok.pad([{k: enc[k][best_w] for k in keys}], return_tensors="pt").to(self.device)
        emb_layer = self.model.get_input_embeddings()
        embeds = emb_layer(b["input_ids"]).detach().requires_grad_(True)
        kwargs = {k: b[k] for k in b if k != "input_ids"}
        out = self.model(inputs_embeds=embeds, **kwargs).logits.float()
        self._window_logit(out)[0].backward()
        g = (embeds.grad[0] * embeds[0]).sum(-1).detach().cpu().numpy()  # signed grad x input per subword
        imp = np.zeros(len(spans))
        starts = np.array([s for s, _ in spans])
        for tok_i, (cs, ce) in enumerate(offsets_all[best_w]):
            if ce <= cs:
                continue
            j = int(np.searchsorted(starts, cs, side="right") - 1)
            if 0 <= j < len(spans) and cs < spans[j][1]:
                imp[j] += g[tok_i]
        return imp
