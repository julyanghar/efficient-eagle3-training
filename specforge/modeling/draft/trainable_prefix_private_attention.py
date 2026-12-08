"""Research training wrappers for the frozen new public and fused v2 forward.

The public contribution uses the installed Flex backward with public or global
output/LSE statistics. The private contribution reuses P2's rowwise backward.
First-order gradients only; no public score matrix is materialized.
"""

import math

import torch
import torch.nn.functional as F
import triton
from torch._higher_order_ops.flex_attention import flex_attention_backward
from torch.fx.experimental.proxy_tensor import make_fx
from torch.nn.attention.flex_attention import AuxRequest, _apply_kernel_options
from torch.utils.checkpoint import checkpoint

from . import split_prefix_private_attention as split
from .joint_split_attention import (
    _RECOMPUTE_CONTEXT,
    _RegionPrivateMerge,
    install_compiler_launches,
)
from .llama3_eagle import _FLEX_ROW_BUCKET, _flex_trim_mask
from .matched_attention import MatchedAttention
from .public_prefix_attention import public_prefix_forward
from .trainable_fused_kernel import fused_prefix_private_training

# Flex's backward HOP consumes FX graphs. The joint graph's output must be a
# list, matching the installed Inductor lowering contract (not a tuple).
_indices = [torch.tensor(0, dtype=torch.int64) for _ in range(4)]
_score_graph = make_fx(lambda s, b, h, m, n: s)(torch.tensor(0.0), *_indices)
_joint_graph = make_fx(lambda s, b, h, m, n, grad: [grad, None, None, None, None])(
    torch.tensor(0.0), *_indices, torch.tensor(0.0)
)
_mask_graph = make_fx(
    lambda b, h, m, n, pos: n <= torch.ops.aten.index.Tensor(pos, [m])
)(*_indices, torch.arange(128))


@torch._dynamo.allow_in_graph
def _flex_backward(q, k, v, out, lse, grad, grad_lse, pos, *blocks):
    options = _apply_kernel_options(q, k, v, False, None, AuxRequest(lse=True))
    # Our LSE is natural log; the internal Flex interface uses base two.
    return flex_attention_backward(
        q,
        k,
        v,
        out,
        lse / math.log(2),
        grad,
        grad_lse * math.log(2),
        _score_graph,
        _joint_graph,
        (*blocks, _mask_graph),
        q.shape[-1] ** -0.5,
        options,
        (),
        (pos,),
    )[:3]


def _public_backward(q, k, v, out, lse, grad, grad_lse, pos, blocks):
    b, h, g, mp, d = q.shape
    dq, dk, dv = _flex_backward(
        q.reshape(b, h * g, mp, d),
        k,
        v,
        out.reshape(b, h * g, mp, d),
        lse.reshape(b, h * g, mp),
        grad.reshape(b, h * g, mp, d),
        grad_lse.reshape(b, h * g, mp),
        pos,
        *blocks,
    )
    return dq.reshape(q.shape), dk, dv


class _Public(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pos, m, *blocks):
        config = (32, 64, 4, 2) if q.dtype == torch.float32 else (128, 64, 8, 3)
        out, lse = public_prefix_forward(q, k, v, pos, m, config=config)
        ctx.set_materialize_grads(False)
        ctx.block_sizes = (blocks[0], blocks[1], blocks[10], blocks[11])
        ctx.save_for_backward(q, k, v, pos, out, lse, *blocks[2:10])
        return out, lse

    @staticmethod
    def backward(ctx, grad, grad_lse):
        q, k, v, pos, out, lse, *block_tensors = ctx.saved_tensors
        a, b, c, d = ctx.block_sizes
        blocks = (a, b, *block_tensors, c, d)
        grad = torch.zeros_like(out) if grad is None else grad.contiguous()
        grad_lse = torch.zeros_like(lse) if grad_lse is None else grad_lse.contiguous()
        dq, dk, dv = _public_backward(q, k, v, out, lse, grad, grad_lse, pos, blocks)
        return dq, dk, dv, None, None, *([None] * 12)


def _private_backward(q, out, lse, grad, m, *private, kernel=None):
    b, h, g, mp, d = q.shape
    depth = len(private) // 2
    ks, vs = tuple(private[:depth]), tuple(private[depth:])
    dq = torch.empty_like(q)
    dao = torch.empty_like(out)
    dla = torch.empty_like(lse)
    dprivate = tuple(
        torch.empty(x.shape, dtype=x.dtype, device=x.device) for x in private
    )
    # Only DQ/DKS/DVS are consumed. These branches depend on global O/LSE,
    # not on public OA/LA. Unused DAO/DLA still count in time and memory.
    (kernel or split._private_merge_bwd)[(triton.cdiv(mp, 2), h, b)](
        q,
        out,
        lse,
        ks,
        vs,
        out,
        lse,
        grad,
        dq,
        dao,
        dla,
        dprivate[:depth],
        dprivate[depth:],
        QS=q.stride(),
        OS=out.stride(),
        LS=lse.stride(),
        DOS=(h * g * mp * d, g * mp * d, mp * d, d, 1),
        KSS=tuple(x.stride() for x in ks),
        VSS=tuple(x.stride() for x in vs),
        M=m,
        MP=mp,
        H=h,
        G=g,
        D=d,
        BD=triton.next_power_of_2(d),
        BR=2,
        T=depth,
        UNPADDED_PRIVATE=ks[0].shape[2] != mp,
        num_warps=4,
    )
    return dq, dprivate


class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pos, m, depth, *private_blocks):
        private, blocks = private_blocks[: 2 * depth], private_blocks[2 * depth :]
        config = (32, 64, 4, 2) if q.dtype == torch.float32 else (128, 64, 8, 3)
        out, o32, lse = fused_prefix_private_training(
            q, k, v, pos, m, *private, config=config
        )
        ctx.m, ctx.depth = m, depth
        ctx.block_sizes = (blocks[0], blocks[1], blocks[10], blocks[11])
        ctx.save_for_backward(q, k, v, pos, o32, lse, *private, *blocks[2:10])
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, pos, out, lse, *saved = ctx.saved_tensors
        private, block_tensors = saved[: 2 * ctx.depth], saved[2 * ctx.depth :]
        a, b, c, d = ctx.block_sizes
        grad = grad.contiguous()
        dq, dk, dv = _public_backward(
            q,
            k,
            v,
            out,
            lse,
            grad,
            torch.zeros_like(lse),
            pos,
            (a, b, *block_tensors, c, d),
        )
        if ctx.depth:
            dpq, dprivate = _private_backward(q, out, lse, grad, ctx.m, *private)
            dq = dq + dpq
        else:
            dprivate = ()
        return dq, dk, dv, None, None, None, *dprivate, *([None] * 12)


def training_core(q, k, v, pos, blocks, fused, *private):
    if torch.compiler.is_compiling():
        for axis in (1, 2, 4):
            torch._dynamo.mark_static(q, axis)
        for x in (k, v):
            for axis in (1, 3):
                torch._dynamo.mark_static(x, axis)
    m = q.shape[-2]
    mp = (m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET * _FLEX_ROW_BUCKET
    qp = (F.pad(q, (0, 0, 0, mp - m)) if mp != m else q).contiguous()
    # Repeated inputs must retain separate gradient edges in compiled autograd.
    private = tuple(x.view_as(x) for x in private)
    if fused:
        out = _Fused.apply(qp, k, v, pos, m, len(private) // 2, *private, *blocks)
    else:
        oa, la = _Public.apply(qp, k, v, pos, m, *blocks)
        out = (
            _RegionPrivateMerge.apply(qp, oa, la, m, 2, 4, *private) if private else oa
        )
    return out[..., :m, :]


def _training_region(q, k, v, pos, blocks, fused, *private):
    if torch.compiler.is_compiling():
        return checkpoint(
            training_core,
            q,
            k,
            v,
            pos,
            blocks,
            fused,
            *private,
            use_reentrant=False,
            context_fn=_RECOMPUTE_CONTEXT,
        )
    return checkpoint(
        training_core, q, k, v, pos, blocks, fused, *private, use_reentrant=False
    )


class TrainablePrefixPrivateAttention:
    def __init__(self, fused):
        install_compiler_launches()
        self.fused = fused
        self.baseline = MatchedAttention("p2", True)
        self.region = torch.compile(_training_region, fullgraph=True, dynamic=True)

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
        if not private:
            return self.baseline(
                q,
                k,
                v,
                positions,
                row_fingerprint=row_fingerprint,
                absolute_positions_cpu=absolute_positions_cpu,
            )
        m = q.shape[-2]
        mp = (m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET * _FLEX_ROW_BUCKET
        pos = F.pad(positions.reshape(-1), (0, mp - m), value=-1)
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
        return self.region(q, k, v, pos, mask.as_tuple()[:-1], self.fused, *private)
