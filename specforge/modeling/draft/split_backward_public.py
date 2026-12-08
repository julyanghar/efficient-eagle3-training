"""Public forward with the same natural LSE plus cached internal LSE for backward."""
import math

import torch
import triton
import triton.language as tl
from torch._higher_order_ops.flex_attention import flex_attention_backward
from torch.nn.attention.flex_attention import AuxRequest, _apply_kernel_options

from .public_prefix_attention import _update_public
from .trainable_prefix_private_attention import _score_graph, _joint_graph, _mask_graph


@triton.jit
def _public_prefix_lse2(Q, K, V, POS, OUT, LSE, LSE2, M, MP, N,
                   KB, VB, KH: tl.constexpr, VH: tl.constexpr,
                   KROW: tl.constexpr, VROW: tl.constexpr,
                   H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    head, batch = tl.program_id(1), tl.program_id(2)
    dims = tl.arange(0, D)
    positions = tl.load(POS + rows, rows < M, -1)
    output_row = (batch * H * G + head) * MP + rows
    q = tl.load(Q + output_row[:, None] * D + dims[None, :],
                rows[:, None] < M, 0)
    acc = tl.zeros((BM, D), tl.float32)
    mass = tl.zeros((BM,), tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    kp, vp = K + batch * KB + head // G * KH, V + batch * VB + head // G * VH
    upper = tl.minimum(N, tl.max(positions, 0) + 1)
    boundary = 0
    if SPLIT:
        # Padded rows cannot constrain visibility of real rows; their outputs
        # are explicitly zeroed below. No ordering assumption about positions.
        lower = tl.min(tl.where(rows < M, positions, N - 1), 0)
        boundary = tl.minimum(upper, tl.maximum(0, tl.minimum(N, lower + 1) // BN * BN))
        acc, mass, maximum = _update_public(
            q, kp, vp, rows, positions, 0, boundary, acc, mass, maximum,
            M, N, D, BN, KROW, VROW, False)
    acc, mass, maximum = _update_public(
        q, kp, vp, rows, positions, boundary, upper, acc, mass, maximum,
        M, N, D, BN, KROW, VROW, True)
    result = acc / tl.where(mass > 0, mass, 1.0)[:, None]
    result = tl.where(rows[:, None] < M, result, 0.0)
    lse = tl.where((rows < M) & (mass > 0),
                   maximum * 0.6931471805599453 + tl.log(mass), -float("inf"))
    tl.store(OUT + output_row[:, None] * D + dims[None, :], result,
             rows[:, None] < MP)
    tl.store(LSE + output_row, lse, rows < MP)
    tl.store(LSE2 + output_row, lse * 1.4426950408889634, rows < MP)


@torch._dynamo.allow_in_graph
def _backward_lse2(q, k, v, out, lse2, grad, grad_lse, pos, *blocks):
    options = _apply_kernel_options(q, k, v, False, None, AuxRequest(lse=True))
    return flex_attention_backward(
        q, k, v, out, lse2, grad, grad_lse * math.log(2),
        _score_graph, _joint_graph, (*blocks, _mask_graph),
        q.shape[-1] ** -0.5, options, (), (pos,),
    )[:3]


class SplitPublic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pos, m, *blocks):
        b, h, g, mp, d = q.shape
        assert q.is_contiguous() and d in (64, 128)
        assert k.shape == v.shape and k.shape[0] == b and k.shape[1] == h and k.shape[3] == d
        assert k.stride(3) == v.stride(3) == 1
        assert 0 <= m <= mp and pos.numel() >= m
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        lse2 = torch.empty_like(lse)
        bm, bn, warps, stages = (32, 64, 4, 2) if q.dtype == torch.float32 else (128, 64, 8, 3)
        if mp:
            _public_prefix_lse2[(triton.cdiv(mp, bm), h * g, b)](
                q, k, v, pos, out, lse, lse2, m, mp, k.shape[2],
                k.stride(0), v.stride(0), k.stride(1), v.stride(1),
                k.stride(2), v.stride(2), h, g, d, bm, bn, True,
                num_warps=4 if warps == 4 else 8, num_stages=2 if stages == 2 else 3,
            )
        ctx.set_materialize_grads(False)
        ctx.block_sizes = (blocks[0], blocks[1], blocks[10], blocks[11])
        ctx.save_for_backward(q, k, v, pos, out, lse2, *blocks[2:10])
        return out, lse

    @staticmethod
    def backward(ctx, grad, grad_lse):
        q, k, v, pos, out, lse2, *block_tensors = ctx.saved_tensors
        a, b, c, d = ctx.block_sizes
        grad = torch.zeros_like(out) if grad is None else grad.contiguous()
        grad_lse = torch.zeros_like(lse2) if grad_lse is None else grad_lse.contiguous()
        batch, h, g, mp, dim = q.shape
        dq, dk, dv = _backward_lse2(
            q.reshape(batch, h * g, mp, dim), k, v,
            out.reshape(batch, h * g, mp, dim), lse2.reshape(batch, h * g, mp),
            grad.reshape(batch, h * g, mp, dim), grad_lse.reshape(batch, h * g, mp),
            pos, a, b, *block_tensors, c, d,
        )
        return dq.reshape(q.shape), dk, dv, None, None, *([None] * 12)
