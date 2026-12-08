"""Public-prefix forward research kernel; private attention is excluded."""

import torch
import triton
import triton.language as tl


@triton.jit
def _update_public(q, K, V, rows, positions, start, stop, acc, mass, maximum,
                   M, N, D: tl.constexpr, BN: tl.constexpr,
                   KROW: tl.constexpr, VROW: tl.constexpr,
                   MASKED: tl.constexpr):
    dims = tl.arange(0, D)
    columns = tl.arange(0, BN)
    scale: tl.constexpr = D ** -0.5 * 1.4426950408889634
    for offset in range(start, stop, BN):
        cols = offset + columns
        k = tl.load(K + cols[:, None] * KROW + dims[None, :],
                    cols[:, None] < N, 0)
        scores = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
        if MASKED:
            legal = ((rows[:, None] < M) & (cols[None, :] < N)
                     & (cols[None, :] <= positions[:, None]))
            scores = tl.where(legal, scores, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(scores, 1))
        safe_maximum = tl.where(next_maximum == -float("inf"), 0.0, next_maximum)
        alpha = tl.exp2(maximum - safe_maximum)
        weights = tl.exp2(scores - safe_maximum[:, None])
        mass = mass * alpha + tl.sum(weights, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + cols[:, None] * VROW + dims[None, :],
                    cols[:, None] < N, 0)
        acc = tl.dot(weights.to(q.dtype), v, acc, input_precision="ieee")
        maximum = next_maximum
    return acc, mass, maximum


@triton.jit
def _public_prefix(Q, K, V, POS, OUT, LSE, M, MP, N,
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


def public_prefix_forward(q, k, v, positions, valid_rows,
                          config=(128, 64, 8, 3), split_visible=True):
    """Return public output and natural LSE on the same padded query domain.

    Q is contiguous [B,Hkv,G,Mpad,D]. K/V are [B,Hkv,N,D] with
    contiguous head vectors and arbitrary batch/head/row strides. Positions
    contains at least valid_rows entries, with the original public upper bounds.
    Padding rows return output zero and LSE minus infinity.
    """
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v)):
        raise RuntimeError("Public forward research kernel has no backward")
    if torch.compiler.is_compiling():
        for axis in (1, 2, 4):
            torch._dynamo.mark_static(q, axis)
        for x in (k, v):
            for axis in (1, 3):
                torch._dynamo.mark_static(x, axis)
    b, h, g, mp, d = q.shape
    assert q.is_contiguous() and d in (64, 128)
    assert k.shape == v.shape and k.shape[0] == b
    assert k.shape[1] == h and k.shape[3] == d
    assert k.stride(3) == v.stride(3) == 1
    assert 0 <= valid_rows <= mp and positions.numel() >= valid_rows
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    if mp == 0:
        return out, lse
    bm, bn, warps, stages = config
    assert warps in (4, 8) and stages in (2, 3)
    _public_prefix[(triton.cdiv(mp, bm), h * g, b)](
        q, k, v, positions, out, lse, valid_rows, mp, k.shape[2],
        k.stride(0), v.stride(0), k.stride(1), v.stride(1),
        k.stride(2), v.stride(2), h, g, d, bm, bn, split_visible,
        num_warps=4 if warps == 4 else 8, num_stages=2 if stages == 2 else 3,
    )
    return out, lse
