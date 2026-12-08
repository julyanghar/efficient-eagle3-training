"""Forward-only research kernel: causal public prefix plus row-private history.

The source is isolated from the accepted P2 branch. Gradients are intentionally
unsupported until a separate backward implementation has been validated.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _prefix_private(
    Q, K, V, POS, KS, VS, OUT, LSE,
    M, N, QS, K0S, V0S, PS, KSS, VSS,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr,
    T: tl.constexpr, FUSED: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    kh, group = head // G, head % G
    dims = tl.arange(0, D)
    columns = tl.arange(0, BN)
    positions = tl.load(POS + rows * PS, rows < M, -1)
    qo = batch * QS[0] + kh * QS[1] + group * QS[2]
    q = tl.load(Q + qo + rows[:, None] * QS[3] + dims[None, :] * QS[4],
                rows[:, None] < M, 0)
    mu = tl.full((BM,), -float("inf"), tl.float32)
    mass = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    scale: tl.constexpr = D ** -0.5 * 1.4426950408889634
    upper = tl.minimum(N, tl.max(positions, 0) + 1)
    for start in range(0, upper, BN):
        cols = start + columns
        k = tl.load(K + batch * K0S[0] + kh * K0S[1]
                    + dims[:, None] * K0S[3] + cols[None, :] * K0S[2],
                    cols[None, :] < N, 0)
        scores = tl.dot(q, k, input_precision="ieee") * scale
        valid = (rows[:, None] < M) & (cols[None, :] < N) & (cols[None, :] <= positions[:, None])
        scores = tl.where(valid, scores, -float("inf"))
        next_mu = tl.maximum(mu, tl.max(scores, 1))
        safe_mu = tl.where(next_mu == -float("inf"), 0.0, next_mu)
        alpha = tl.exp2(mu - safe_mu)
        weights = tl.exp2(scores - safe_mu[:, None])
        v = tl.load(V + batch * V0S[0] + kh * V0S[1]
                    + cols[:, None] * V0S[2] + dims[None, :] * V0S[3],
                    cols[:, None] < N, 0)
        acc = acc * alpha[:, None]
        acc = tl.dot(weights.to(q.dtype), v, acc, input_precision="ieee")
        mass = mass * alpha + tl.sum(weights, 1)
        mu = next_mu
    if FUSED:
        for j in tl.static_range(T):
            k = tl.load(KS[j] + batch * KSS[j][0] + kh * KSS[j][1]
                        + rows[:, None] * KSS[j][2] + dims[None, :] * KSS[j][3],
                        rows[:, None] < M, 0).to(tl.float32)
            v = tl.load(VS[j] + batch * VSS[j][0] + kh * VSS[j][1]
                        + rows[:, None] * VSS[j][2] + dims[None, :] * VSS[j][3],
                        rows[:, None] < M, 0).to(tl.float32)
            score = tl.sum(q.to(tl.float32) * k, 1) * scale
            next_mu = tl.maximum(mu, score)
            alpha, weight = tl.exp2(mu - next_mu), tl.exp2(score - next_mu)
            acc = acc * alpha[:, None] + weight[:, None] * v
            mass = mass * alpha + weight
            mu = next_mu
    denominator = tl.where(mass > 0, mass, 1.0)
    result = acc / denominator[:, None]
    output_row = (batch * H * G + head) * M + rows
    tl.store(OUT + output_row[:, None] * D + dims[None, :], result, rows[:, None] < M)
    lse = tl.where(mass > 0, mu * 0.6931471805599453 + tl.log(mass), -float("inf"))
    tl.store(LSE + output_row, lse, rows < M)


# A flat outer signature lets Dynamo trace tensor arguments individually.
# The generated wrapper below delegates to the single mathematical definition.


@triton.jit
def _flat_prefix_private(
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
    LSE,
    M,
    N,
    QS0,
    QS1,
    QS2,
    QS3,
    QS4,
    K0S0,
    K0S1,
    K0S2,
    K0S3,
    V0S0,
    V0S1,
    V0S2,
    V0S3,
    PS,
    KSS00,
    KSS01,
    KSS02,
    KSS03,
    KSS10,
    KSS11,
    KSS12,
    KSS13,
    KSS20,
    KSS21,
    KSS22,
    KSS23,
    KSS30,
    KSS31,
    KSS32,
    KSS33,
    KSS40,
    KSS41,
    KSS42,
    KSS43,
    KSS50,
    KSS51,
    KSS52,
    KSS53,
    VSS00,
    VSS01,
    VSS02,
    VSS03,
    VSS10,
    VSS11,
    VSS12,
    VSS13,
    VSS20,
    VSS21,
    VSS22,
    VSS23,
    VSS30,
    VSS31,
    VSS32,
    VSS33,
    VSS40,
    VSS41,
    VSS42,
    VSS43,
    VSS50,
    VSS51,
    VSS52,
    VSS53,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    FUSED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr
):
    _prefix_private(
        Q, K, V, POS, (PK0, PK1, PK2, PK3, PK4, PK5,), (PV0, PV1, PV2, PV3, PV4, PV5,), OUT, LSE,
        M, N, (QS0, QS1, QS2, QS3, QS4,), (K0S0, K0S1, K0S2, K0S3,), (V0S0, V0S1, V0S2, V0S3,), PS,
        ((KSS00, KSS01, KSS02, KSS03,), (KSS10, KSS11, KSS12, KSS13,), (KSS20, KSS21, KSS22, KSS23,), (KSS30, KSS31, KSS32, KSS33,), (KSS40, KSS41, KSS42, KSS43,), (KSS50, KSS51, KSS52, KSS53,),),
        ((VSS00, VSS01, VSS02, VSS03,), (VSS10, VSS11, VSS12, VSS13,), (VSS20, VSS21, VSS22, VSS23,), (VSS30, VSS31, VSS32, VSS33,), (VSS40, VSS41, VSS42, VSS43,), (VSS50, VSS51, VSS52, VSS53,),),
        H, G, D, T, FUSED, BM, BN,
    )


def prefix_private_forward(q, k0, v0, positions, *private, fused=True, config=(32, 64, 4, 2)):
    """Return output[B,Hkv,G,M,D] and natural-log LSE[B,Hkv,G,M].

    Public key j is valid iff j <= positions[row]. Each private tensor is
    [B,Hkv,M,D], already aligned to query rows. No private layout conversion.
    This function supports forward only and refuses gradient-enabled inputs.
    """
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k0, v0, *private)):
        raise RuntimeError("Fused research forward has no validated backward")
    b, h, g, m, d = q.shape
    depth = len(private) // 2
    assert len(private) % 2 == 0 and depth <= 6 and d in (64, 128)
    assert positions.ndim == 1 and positions.shape[0] == m
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    if m == 0:
        return out, lse
    ks = tuple(private[:depth]) + (k0,) * (6 - depth)
    vs = tuple(private[depth:]) + (v0,) * (6 - depth)
    bm, bn, warps, stages = config
    assert warps in (4, 8) and stages == 2
    _flat_prefix_private[(triton.cdiv(m, bm), h * g, b)](
        q, k0, v0, positions, *ks, *vs, out, lse, m, k0.shape[2],
        *q.stride(), *k0.stride(), *v0.stride(), positions.stride(0),
        *(s for x in ks for s in x.stride()),
        *(s for x in vs for s in x.stride()),
        h, g, d, depth, fused, bm, bn,
        num_warps=4 if warps == 4 else 8, num_stages=2,
    )
    return out, lse
