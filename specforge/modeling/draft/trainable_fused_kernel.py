"""Training forward: same v2 accumulation, plus FP32 output saved for backward."""

import torch
import triton
import triton.language as tl

from .public_prefix_attention import _update_public


@triton.jit
def _fused_training(
    Q,
    K,
    V,
    POS,
    KS,
    VS,
    OUT,
    O32,
    LSE,
    LSE2,
    M,
    MP,
    N,
    KB,
    VB,
    KH: tl.constexpr,
    VH: tl.constexpr,
    KROW: tl.constexpr,
    VROW: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    KTM: tl.constexpr,
    VTM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CACHE_LSE2: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    head, batch = tl.program_id(1), tl.program_id(2)
    dims = tl.arange(0, D)
    positions = tl.load(POS + rows, rows < M, -1)
    output_row = (batch * H * G + head) * MP + rows
    q = tl.load(Q + output_row[:, None] * D + dims[None, :], rows[:, None] < M, 0)
    acc = tl.zeros((BM, D), tl.float32)
    mass = tl.zeros((BM,), tl.float32)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    kp = K + batch * KB + head // G * KH
    vp = V + batch * VB + head // G * VH
    upper = tl.minimum(N, tl.max(positions, 0) + 1)
    lower = tl.min(tl.where(rows < M, positions, N - 1), 0)
    boundary = tl.minimum(upper, tl.maximum(0, tl.minimum(N, lower + 1) // BN * BN))
    acc, mass, maximum = _update_public(
        q,
        kp,
        vp,
        rows,
        positions,
        0,
        boundary,
        acc,
        mass,
        maximum,
        M,
        N,
        D,
        BN,
        KROW,
        VROW,
        False,
    )
    acc, mass, maximum = _update_public(
        q,
        kp,
        vp,
        rows,
        positions,
        boundary,
        upper,
        acc,
        mass,
        maximum,
        M,
        N,
        D,
        BN,
        KROW,
        VROW,
        True,
    )
    # Existing gather returns contiguous old histories; the current history
    # is either contiguous or a dense time-major view. No packing is added.
    for j in tl.static_range(T):
        if j == T - 1 and KTM:
            ko = ((batch * M + rows[:, None]) * H + head // G) * D + dims[None, :]
        else:
            ko = ((batch * H + head // G) * M + rows[:, None]) * D + dims[None, :]
        key = tl.load(KS[j] + ko, rows[:, None] < M, 0).to(tl.float32)
        score = tl.sum(q.to(tl.float32) * key, 1) * (D**-0.5 * 1.4426950408889634)
        next_maximum = tl.maximum(maximum, score)
        alpha = tl.exp2(maximum - next_maximum)
        weight = tl.exp2(score - next_maximum)
        mass = mass * alpha + weight
        if j == T - 1 and VTM:
            vo = ((batch * M + rows[:, None]) * H + head // G) * D + dims[None, :]
        else:
            vo = ((batch * H + head // G) * M + rows[:, None]) * D + dims[None, :]
        value = tl.load(VS[j] + vo, rows[:, None] < M, 0).to(tl.float32)
        acc = acc * alpha[:, None] + weight[:, None] * value
        maximum = next_maximum
    result = acc / tl.where(mass > 0, mass, 1.0)[:, None]
    result = tl.where(rows[:, None] < M, result, 0.0)
    lse = tl.where(
        (rows < M) & (mass > 0),
        maximum * 0.6931471805599453 + tl.log(mass),
        -float("inf"),
    )
    tl.store(OUT + output_row[:, None] * D + dims[None, :], result, rows[:, None] < MP)
    tl.store(O32 + output_row[:, None] * D + dims[None, :], result, rows[:, None] < MP)
    tl.store(LSE + output_row, lse, rows < MP)
    if CACHE_LSE2:
        tl.store(LSE2 + output_row, lse * 1.4426950408889634, rows < MP)


@triton.jit
def _flat_fused_training(
    Q,
    K,
    V,
    POS,
    PK0,
    PK1,
    PK2,
    PK3,
    PK4,
    PK5,
    PV0,
    PV1,
    PV2,
    PV3,
    PV4,
    PV5,
    OUT,
    O32,
    LSE,
    LSE2,
    M,
    MP,
    N,
    KB,
    VB,
    KH: tl.constexpr,
    VH: tl.constexpr,
    KROW: tl.constexpr,
    VROW: tl.constexpr,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    KTM: tl.constexpr,
    VTM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    CACHE_LSE2: tl.constexpr,
):
    _fused_training(
        Q,
        K,
        V,
        POS,
        (
            PK0,
            PK1,
            PK2,
            PK3,
            PK4,
            PK5,
        ),
        (
            PV0,
            PV1,
            PV2,
            PV3,
            PV4,
            PV5,
        ),
        OUT,
        O32,
        LSE,
        LSE2,
        M,
        MP,
        N,
        KB,
        VB,
        KH,
        VH,
        KROW,
        VROW,
        H,
        G,
        D,
        T,
        KTM,
        VTM,
        BM,
        BN,
        CACHE_LSE2,
    )


def _private_time_major(x, b, h, m, d, last):
    assert x.shape == (b, h, m, d) and x.stride(3) == 1
    assert b == 1 or x.stride(0) == h * m * d
    contiguous = (h == 1 or x.stride(1) == m * d) and (m == 1 or x.stride(2) == d)
    if contiguous:
        return False
    assert last and (h == 1 or x.stride(1) == d) and (m == 1 or x.stride(2) == h * d)
    return True


def fused_prefix_private_training(
    q, k, v, positions, valid_rows, *private, config=(128, 64, 8, 3),
    cache_lse2=False, kernel=None,
):
    """Padded contiguous Q; row-aligned, unpacked private histories.

    Old private histories must be contiguous [B,Hkv,M,D]; the last may
    instead be a dense [B,M,Hkv,D] view. These are the existing model/gather
    layouts. Return padded BF16/FP32 output, FP32 output, and natural-log LSE.
    With cache_lse2=True, also return base-two LSE for the public backward.
    Use through the separate first-order autograd wrapper.
    """
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, *private)):
        raise RuntimeError("Use the training autograd wrapper for gradients")
    if torch.compiler.is_compiling():
        for axis in (1, 2, 4):
            torch._dynamo.mark_static(q, axis)
        for x in (k, v):
            for axis in (1, 3):
                torch._dynamo.mark_static(x, axis)
    b, h, g, mp, d = q.shape
    depth = len(private) // 2
    assert q.is_contiguous() and d in (64, 128)
    assert (
        positions.ndim == 1
        and positions.stride(0) == 1
        and positions.numel() >= valid_rows
    )
    assert 0 <= valid_rows <= mp and len(private) % 2 == 0 and depth <= 6
    assert (
        k.shape == v.shape and k.shape[0] == b and k.shape[1] == h and k.shape[3] == d
    )
    assert k.stride(3) == v.stride(3) == 1
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    o32 = torch.empty(q.shape, device=q.device, dtype=torch.float32)
    lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    lse2 = torch.empty_like(lse) if cache_lse2 else lse
    if mp == 0:
        return (out, o32, lse, lse2) if cache_lse2 else (out, o32, lse)
    ktm, vtm = False, False
    for i, x in enumerate(private):
        flag = _private_time_major(x, b, h, valid_rows, d, i % depth == depth - 1)
        if i == depth - 1:
            ktm = flag
        if i == len(private) - 1:
            vtm = flag
    ks = tuple(private[:depth]) + (k,) * (6 - depth)
    vs = tuple(private[depth:]) + (v,) * (6 - depth)
    bm, bn, warps, stages = config
    assert warps in (4, 8) and stages in (2, 3)
    (kernel or _flat_fused_training)[(triton.cdiv(mp, bm), h * g, b)](
        q,
        k,
        v,
        positions,
        *ks,
        *vs,
        out,
        o32,
        lse,
        lse2,
        valid_rows,
        mp,
        k.shape[2],
        k.stride(0),
        v.stride(0),
        k.stride(1),
        v.stride(1),
        k.stride(2),
        v.stride(2),
        h,
        g,
        d,
        depth,
        ktm,
        vtm,
        bm,
        bn,
        cache_lse2,
        num_warps=4 if warps == 4 else 8,
        num_stages=2 if stages == 2 else 3,
    )
    return (out, o32, lse, lse2) if cache_lse2 else (out, o32, lse)
