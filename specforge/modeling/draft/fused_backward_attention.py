"""Fused public/private forward with shared padded Q and cached backward LSE.

Inputs and masks follow TrainablePrefixPrivateAttention. Private histories are
row-aligned [B,Hkv,M,D]; Q is [B,Hkv,G,M,D]. The fused forward returns the global
normalized output and saves its FP32 value and both LSE bases for backward.
Only first-order gradients are supported, as in the preceding training path.
"""

import torch
from torch.utils.checkpoint import checkpoint

from .joint_split_attention import _RECOMPUTE_CONTEXT
from .llama3_eagle import _FLEX_ROW_BUCKET
from .split_backward_attention import _PadQuery
from .split_backward_public import _backward_lse2
from .trainable_fused_kernel import fused_prefix_private_training
from .trainable_prefix_private_attention import (
    TrainablePrefixPrivateAttention,
    _private_backward,
)


class _FusedCached(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pos, m, depth, *private_blocks):
        private, blocks = private_blocks[:2 * depth], private_blocks[2 * depth:]
        config = (32, 64, 4, 2) if q.dtype == torch.float32 else (128, 64, 8, 3)
        out, o32, lse, lse2 = fused_prefix_private_training(
            q, k, v, pos, m, *private, config=config, cache_lse2=True
        )
        ctx.m, ctx.depth = m, depth
        ctx.block_sizes = (blocks[0], blocks[1], blocks[10], blocks[11])
        ctx.save_for_backward(q, k, v, pos, o32, lse, lse2, *private, *blocks[2:10])
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, pos, out, lse, lse2, *saved = ctx.saved_tensors
        private, block_tensors = saved[:2 * ctx.depth], saved[2 * ctx.depth:]
        a, b, c, d = ctx.block_sizes
        batch, h, g, mp, dim = q.shape
        grad = grad.contiguous()
        # Global O/LSE make the public and private score derivatives share the
        # same normalization. No gradient is exposed for the saved global LSE.
        dq, dk, dv = _backward_lse2(
            q.reshape(batch, h * g, mp, dim), k, v,
            out.reshape(batch, h * g, mp, dim), lse2.reshape(batch, h * g, mp),
            grad.reshape(batch, h * g, mp, dim),
            torch.zeros_like(lse2).reshape(batch, h * g, mp),
            pos, a, b, *block_tensors, c, d,
        )
        dq = dq.reshape(q.shape)
        if ctx.depth:
            dpq, dprivate = _private_backward(q, out, lse, grad, ctx.m, *private)
            dq = dq + dpq
        else:
            dprivate = ()
        return dq, dk, dv, None, None, None, *dprivate, *([None] * 12)


def fused_math_core(q, k, v, pos, blocks, *private):
    if torch.compiler.is_compiling():
        for axis in (1, 2, 4):
            torch._dynamo.mark_static(q, axis)
        for x in (k, v):
            for axis in (1, 3):
                torch._dynamo.mark_static(x, axis)
    m = q.shape[-2]
    mp = (m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET * _FLEX_ROW_BUCKET
    qp = _PadQuery.apply(q, mp)
    # Preserve distinct autograd edges even if two histories alias one input.
    private = tuple(x.view_as(x) for x in private)
    out = _FusedCached.apply(qp, k, v, pos, m, len(private) // 2, *private, *blocks)
    return out[..., :m, :]


def _fused_checkpoint_region(q, k, v, pos, blocks, fused, *private):
    assert fused
    if torch.compiler.is_compiling():
        return checkpoint(
            fused_math_core, q, k, v, pos, blocks, *private,
            use_reentrant=False, context_fn=_RECOMPUTE_CONTEXT,
        )
    return checkpoint(fused_math_core, q, k, v, pos, blocks, *private, use_reentrant=False)


class FusedBackwardAttention(TrainablePrefixPrivateAttention):
    def __init__(self):
        super().__init__(True)
        self.region = torch.compile(_fused_checkpoint_region, fullgraph=True, dynamic=True)
