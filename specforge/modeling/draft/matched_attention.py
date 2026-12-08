"""B0 and P2 with the same preparation and whole-checkpoint compilation scope."""

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from torch.utils.checkpoint import checkpoint

from .joint_split_attention import (
    _RECOMPUTE_CONTEXT,
    _checkpoint_region,
    install_compiler_launches,
)
from .llama3_eagle import _FLEX_ROW_BUCKET, _flex_trim_mask, _trimmed_attention_flex

_B0_FLEX = torch.compile(flex_attention, dynamic=True)


def _b0_math_core(q, k0, v0, block_mask, *private):
    for axis in (1, 2, 4):
        torch._dynamo.mark_static(q, axis)
    b, h, g, m, d = q.shape
    mp = ((m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET) * _FLEX_ROW_BUCKET
    qp = F.pad(q, (0, 0, 0, mp - m)) if mp != m else q
    pv = tuple(F.pad(x, (0, 0, 0, mp - m)) if mp != m else x for x in private)
    depth = len(pv) // 2
    k = torch.cat((k0, *pv[:depth]), dim=2)
    v = torch.cat((v0, *pv[depth:]), dim=2)
    options = None
    if q.dtype == torch.float32 and d >= 128:
        options = {"fwd_BLOCK_M": 32, "fwd_BLOCK_N": 32, "fwd_num_stages": 1}
    call = flex_attention if torch.compiler.is_compiling() else _B0_FLEX
    out = call(
        qp.reshape(b, h * g, mp, d),
        k,
        v,
        block_mask=block_mask,
        enable_gqa=True,
        kernel_options=options,
    )
    return out.reshape(b, h, g, mp, d)[..., :m, :]


def _b0_checkpoint_region(q, k0, v0, mask, *private):
    if torch.compiler.is_compiling():
        return checkpoint(
            _b0_math_core,
            q,
            k0,
            v0,
            mask,
            *private,
            use_reentrant=False,
            context_fn=_RECOMPUTE_CONTEXT,
        )
    return checkpoint(_b0_math_core, q, k0, v0, mask, *private, use_reentrant=False)


class MatchedAttention:
    def __init__(self, backend, compiled):
        assert backend in ("b0", "p2")
        self.backend = backend
        if backend == "p2":
            install_compiler_launches()
        core = _b0_checkpoint_region if backend == "b0" else _checkpoint_region
        self.region = (
            torch.compile(core, fullgraph=True, dynamic=True) if compiled else core
        )

    def __call__(
        self,
        q,
        k0,
        v0,
        positions,
        *private,
        row_fingerprint=None,
        absolute_positions_cpu=None,
    ):
        if not private:
            return checkpoint(
                _trimmed_attention_flex,
                q,
                k0,
                v0,
                positions,
                row_fingerprint=row_fingerprint,
                absolute_positions_cpu=absolute_positions_cpu,
                use_reentrant=False,
            )
        m = q.shape[-2]
        mp = ((m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET) * _FLEX_ROW_BUCKET
        pos = F.pad(positions.reshape(-1), (0, mp - m))
        depth = len(private) // 2 if self.backend == "b0" else 0
        mask = _flex_trim_mask(
            pos,
            m,
            mp,
            k0.shape[-2],
            depth,
            q.device,
            row_fingerprint=row_fingerprint,
            absolute_positions_cpu=absolute_positions_cpu,
        )
        if self.backend == "b0":
            return self.region(q, k0, v0, mask, *private)
        return self.region(q, k0, v0, mask, False, *private)
