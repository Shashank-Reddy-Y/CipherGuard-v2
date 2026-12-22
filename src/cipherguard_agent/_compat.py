"""Runtime compatibility shims (each one is recorded in run manifests via ``applied_shims``).

torch 2.16 no longer exposes ``torch.jit.script``, but transformers 4.57.6 decorates helper functions in
``models/deberta_v2/modeling_deberta_v2.py`` with ``@torch.jit.script`` at import time. TorchScript only
compiles a function; the eager Python function computes identical tensor operations, so an identity
decorator is numerically equivalent. Applied before any transformers import.
"""
from __future__ import annotations

applied_shims: list[str] = []


def apply() -> list[str]:
    import torch

    if not hasattr(torch.jit, "script"):
        def _identity_script(obj=None, *args, **kwargs):  # noqa: ANN001
            if obj is None:
                return lambda f: f
            return obj

        torch.jit.script = _identity_script  # type: ignore[attr-defined]
        if "torch.jit.script=identity" not in applied_shims:
            applied_shims.append("torch.jit.script=identity")
    return applied_shims
