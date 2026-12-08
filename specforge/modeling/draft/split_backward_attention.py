"""New-split backward research: materialize padded Q once for all consumers."""
import functools

import torch
import triton
import triton.language as tl
from torch.utils.checkpoint import checkpoint

from .joint_split_attention import _RECOMPUTE_CONTEXT, _RegionPrivateMerge
from .llama3_eagle import _FLEX_ROW_BUCKET
from .trainable_prefix_private_attention import _Public, TrainablePrefixPrivateAttention
from .split_backward_public import SplitPublic


@triton.jit
def _pad_query(Q, OUT, M, MP, H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
               S0, S1, S2, S3, S4, NUMEL, XBLOCK: tl.constexpr):
    x = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
    d = x % D
    row = (x // D) % MP
    head = x // (D * MP)
    group = head % G
    h = (head // G) % H
    b = head // (G * H)
    value = tl.load(Q + b * S0 + h * S1 + group * S2 + row * S3 + d * S4,
                    (x < NUMEL) & (row < M), 0)
    tl.store(OUT + x, value, x < NUMEL)


class _PadQuery(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, mp):
        b, h, g, m, d = q.shape
        ctx.m = m
        if mp == m and q.is_contiguous():
            return q
        out = torch.empty((b, h, g, mp, d), device=q.device, dtype=q.dtype)
        count = b * h * g * mp * d
        _pad_query[(triton.cdiv(count, 1024),)](
            q, out, m, mp, h, g, d, *q.stride(), count, 1024, num_warps=4
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad[..., :ctx.m, :], None


def split_math_core(q, k, v, pos, blocks, *private, cache_lse2=True):
    if torch.compiler.is_compiling():
        for axis in (1, 2, 4):
            torch._dynamo.mark_static(q, axis)
        for x in (k, v):
            for axis in (1, 3):
                torch._dynamo.mark_static(x, axis)
    m = q.shape[-2]
    mp = (m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET * _FLEX_ROW_BUCKET
    qp = _PadQuery.apply(q, mp)
    private = tuple(x.view_as(x) for x in private)
    public = SplitPublic if cache_lse2 else _Public
    oa, la = public.apply(qp, k, v, pos, m, *blocks)
    out = _RegionPrivateMerge.apply(qp, oa, la, m, 2, 4, *private) if private else oa
    return out[..., :m, :]


def split_checkpoint_region(q, k, v, pos, blocks, fused, *private, cache_lse2=True):
    assert not fused
    if torch.compiler.is_compiling():
        return checkpoint(
            split_math_core, q, k, v, pos, blocks, *private,
            use_reentrant=False, context_fn=_RECOMPUTE_CONTEXT, cache_lse2=cache_lse2,
        )
    return checkpoint(split_math_core, q, k, v, pos, blocks, *private, use_reentrant=False, cache_lse2=cache_lse2)


class SplitBackwardAttention(TrainablePrefixPrivateAttention):
    def __init__(self, cache_lse2=True):
        super().__init__(False)
        self.region = torch.compile(
            functools.partial(split_checkpoint_region, cache_lse2=cache_lse2),
            fullgraph=True, dynamic=True,
        )
