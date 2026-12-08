"""Fused public/private attention without a per-depth compiled region.

``FusedBackwardAttention`` (v4) wraps the fused forward and its backward in a
``torch.compile(fullgraph=True, dynamic=True)`` checkpoint region. Every TTT
depth passes a different number of private histories, so the region compiles
one joint forward/backward graph per depth, and TTT step 0 compiles a separate
Flex forward/backward on top. That compile work is the whole first-epoch
forward gap against AngelSpec.

Here the same kernels run eagerly inside one autograd Function that keeps the
checkpoint contract: forward saves only its inputs, backward recomputes the
fused forward (FP32 output and both LSE bases) and then runs the existing
public Flex backward and private rowwise backward. Only the public Flex
backward needs Inductor's lowering; it is compiled once, as a standalone graph
that every depth shares because it never sees the private histories.
Step 0 uses the same fused kernel with depth 0 instead of the separately
compiled Flex path.
"""

import torch
import triton

from . import split_prefix_private_attention as split
from .llama3_eagle import _FLEX_ROW_BUCKET, _flex_trim_mask
from .split_backward_public import _backward_lse2
from .trainable_fused_kernel import _flat_fused_training, fused_prefix_private_training
from .trainable_prefix_private_attention import _private_backward

# Eagerly launched Triton kernels specialize integer arguments on ``== 1`` and
# ``% 16 == 0``. The row count M and key count N change with every sample, so
# the default would recompile each private-depth variant whenever a sample
# flips either property. They only bound masks and loops, so these copies of
# the same kernels skip that specialization. (Inductor-launched v4 uses the
# originals unchanged.)
_FUSED_KERNEL = triton.jit(do_not_specialize=["M", "N"])(_flat_fused_training.fn)
# install_compiler_launches() may already have wrapped the module attribute.
_PRIVATE_BACKWARD_KERNEL = triton.jit(do_not_specialize=["M"])(
    getattr(split._private_merge_bwd, "native", split._private_merge_bwd).fn
)


def _public_backward(q, k, v, out, lse2, grad, grad_lse, pos, *blocks):
    if torch.compiler.is_compiling():
        for x in (q, out, grad):
            for axis in (1, 3):
                torch._dynamo.mark_static(x, axis)
        for x in (k, v):
            for axis in (1, 3):
                torch._dynamo.mark_static(x, axis)
    return _backward_lse2(q, k, v, out, lse2, grad, grad_lse, pos, *blocks)


_PUBLIC_BACKWARD = torch.compile(_public_backward, fullgraph=True, dynamic=True)


def _pad_rows(q, mp):
    """Zero rows [m, mp), contiguous; the same values v4's _PadQuery writes."""
    m = q.shape[-2]
    return torch.nn.functional.pad(q, (0, 0, 0, mp - m)).contiguous()


def _fused_forward(qp, k, v, pos, m, private):
    config = (32, 64, 4, 2) if qp.dtype == torch.float32 else (128, 64, 8, 3)
    return fused_prefix_private_training(
        qp, k, v, pos, m, *private, config=config, cache_lse2=True,
        kernel=_FUSED_KERNEL,
    )


class _EagerFused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pos, m, mp, depth, *private_blocks):
        private, blocks = private_blocks[: 2 * depth], private_blocks[2 * depth :]
        qp = _pad_rows(q, mp)
        out, _, _, _ = _fused_forward(qp, k, v, pos, m, private)
        ctx.m, ctx.mp, ctx.depth = m, mp, depth
        ctx.block_sizes = (blocks[0], blocks[1], blocks[10], blocks[11])
        ctx.save_for_backward(q, k, v, pos, *private, *blocks[2:10])
        return out[..., :m, :]

    @staticmethod
    def backward(ctx, grad):
        q, k, v, pos, *saved = ctx.saved_tensors
        private, block_tensors = saved[: 2 * ctx.depth], saved[2 * ctx.depth :]
        m, mp = ctx.m, ctx.mp
        a, b, c, d = ctx.block_sizes
        # Recompute exactly what the checkpointed v4 region recomputes.
        qp = _pad_rows(q, mp)
        _, o32, lse, lse2 = _fused_forward(qp, k, v, pos, m, private)
        batch, h, g, _, dim = qp.shape
        gp = grad.new_zeros(qp.shape)
        gp[..., :m, :] = grad
        dq, dk, dv = _PUBLIC_BACKWARD(
            qp.reshape(batch, h * g, mp, dim),
            k,
            v,
            o32.reshape(batch, h * g, mp, dim),
            lse2.reshape(batch, h * g, mp),
            gp.reshape(batch, h * g, mp, dim),
            torch.zeros_like(lse2).reshape(batch, h * g, mp),
            pos,
            a,
            b,
            *block_tensors,
            c,
            d,
        )
        dq = dq.reshape(qp.shape)
        if ctx.depth:
            dpq, dprivate = _private_backward(
                qp, o32, lse, gp, m, *private, kernel=_PRIVATE_BACKWARD_KERNEL
            )
            dq = dq + dpq
        else:
            dprivate = ()
        return (
            dq[..., :m, :],
            dk,
            dv,
            None,
            None,
            None,
            None,
            *dprivate,
            *([None] * 12),
        )


class EagerFusedBackwardAttention:
    """Drop-in ``attention_region`` with the v4 call contract."""

    def __call__(
        self,
        q,
        k,
        v,
        positions,
        *private,
        row_fingerprint=None,
        absolute_positions_cpu=None,
    ):
        m = q.shape[-2]
        mp = (m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET * _FLEX_ROW_BUCKET
        pos = torch.nn.functional.pad(positions.reshape(-1), (0, mp - m), value=-1)
        mask = _flex_trim_mask(
            pos,
            m,
            mp,
            k.shape[-2],
            0,
            q.device,
            row_fingerprint=row_fingerprint,
            absolute_positions_cpu=absolute_positions_cpu,
        )
        # Distinct views keep separate gradient edges if two histories alias.
        private = tuple(x.view_as(x) for x in private)
        return _EagerFused.apply(
            q, k, v, pos, m, mp, len(private) // 2, *private, *mask.as_tuple()[:-1]
        )
