"""Research split attention; stage gates live in the private experiment harness."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.attention.flex_attention import AuxRequest, flex_attention

_PREFIX_FLEX = None


def prefix_attention(
    q, k0, v0, positions, m, row_fingerprint=None, absolute_positions_cpu=None
):
    """Padded [B,Hq,Mpad,D] Q, original positions, output and natural-log LSE."""
    from .llama3_eagle import _flex_trim_mask

    global _PREFIX_FLEX
    if _PREFIX_FLEX is None:
        _PREFIX_FLEX = torch.compile(flex_attention, dynamic=True)
    block_mask = _flex_trim_mask(
        positions,
        m,
        q.shape[-2],
        k0.shape[-2],
        0,
        q.device,
        row_fingerprint=row_fingerprint,
        absolute_positions_cpu=absolute_positions_cpu,
    )
    # Ada cannot fit the default FP32 D128 forward tile in shared memory.
    # This is the high-precision oracle path; BF16 training retains defaults.
    options = None
    if q.dtype == torch.float32 and q.shape[-1] >= 128:
        options = {"fwd_BLOCK_M": 32, "fwd_BLOCK_N": 32, "fwd_num_stages": 1}
    output, aux = _PREFIX_FLEX(
        q,
        k0,
        v0,
        block_mask=block_mask,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
        kernel_options=options,
    )
    return output, aux.lse


def split_attention(q, k0, v0, positions, *diag_kv, row_fingerprint=None):
    """P1: prefix Flex plus differentiable same-chain scores and stable merge."""
    from .llama3_eagle import _FLEX_ROW_BUCKET, _trimmed_attention_flex

    depth = len(diag_kv) // 2
    if depth == 0:
        return _trimmed_attention_flex(
            q, k0, v0, positions, row_fingerprint=row_fingerprint
        )
    b, kvh, groups, m, d = q.shape
    mp = ((m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET) * _FLEX_ROW_BUCKET
    qp = F.pad(q, (0, 0, 0, mp - m)) if mp != m else q
    pos = F.pad(positions.reshape(-1), (0, mp - m))
    private = [F.pad(x, (0, 0, 0, mp - m)) if mp != m else x for x in diag_kv]
    ks, vs = private[:depth], private[depth:]
    oa, la = prefix_attention(
        qp.reshape(b, kvh * groups, mp, d), k0, v0, pos, m, row_fingerprint
    )
    oa = oa.reshape(b, kvh, groups, mp, d)
    la = la.reshape(b, kvh, groups, mp)
    active = torch.arange(mp, device=q.device) < m
    # A finite inactive branch avoids (-inf)-(-inf), including its backward.
    la = torch.where(active, la, 0.0)
    q32 = qp.float()
    scores = torch.stack(
        [(q32 * key[:, :, None].float()).sum(-1) / d**0.5 for key in ks], dim=-1
    )
    scores = scores.masked_fill(~active[:, None], -torch.inf)
    maximum = torch.maximum(la, scores.amax(-1))
    wa = (la - maximum).exp()
    weights = (scores - maximum[..., None]).exp()
    denominator = wa + weights.sum(-1)
    numerator = wa[..., None] * oa.float()
    for index, value in enumerate(vs):
        numerator = numerator + weights[..., index, None] * value[:, :, None].float()
    out = numerator / denominator[..., None]
    return out[..., :m, :].to(q.dtype)


@triton.jit
def _private_merge_fwd(
    Q,
    OA,
    LA,
    KS,
    VS,
    OUT,
    O32,
    L,
    QS,
    OS,
    LS,
    KSS,
    VSS,
    M,
    MP,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
    T: tl.constexpr,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    h, b = tl.program_id(1), tl.program_id(2)
    g, d = tl.arange(0, G), tl.arange(0, BD)
    valid = (r[:, None, None] < M) & (d[None, None, :] < D)
    qo = (
        b * QS[0]
        + h * QS[1]
        + g[None, :, None] * QS[2]
        + r[:, None, None] * QS[3]
        + d[None, None, :] * QS[4]
    )
    ao = (
        b * OS[0]
        + h * OS[1]
        + g[None, :, None] * OS[2]
        + r[:, None, None] * OS[3]
        + d[None, None, :] * OS[4]
    )
    lo = b * LS[0] + h * LS[1] + g[None, :] * LS[2] + r[:, None] * LS[3]
    q = tl.load(Q + qo, valid, 0).to(tl.float32)
    acc = tl.load(OA + ao, valid, 0).to(tl.float32)
    maximum = tl.load(LA + lo, r[:, None] < M, 0).to(tl.float32)
    mass = tl.full((BR, G), 1.0, tl.float32)
    # The prefix contributes mass exp(LA) and numerator exp(LA)*OA.
    for j in tl.static_range(T):
        ko = (
            b * KSS[j][0]
            + h * KSS[j][1]
            + r[:, None] * KSS[j][2]
            + d[None, :] * KSS[j][3]
        )
        vo = (
            b * VSS[j][0]
            + h * VSS[j][1]
            + r[:, None] * VSS[j][2]
            + d[None, :] * VSS[j][3]
        )
        k = tl.load(KS[j] + ko, (r[:, None] < M) & (d[None, :] < D), 0).to(tl.float32)
        v = tl.load(VS[j] + vo, (r[:, None] < M) & (d[None, :] < D), 0).to(tl.float32)
        score = tl.sum(q * k[:, None, :], 2) * (D**-0.5)
        new_max = tl.maximum(maximum, score)
        old_weight, weight = tl.exp(maximum - new_max), tl.exp(score - new_max)
        mass = mass * old_weight + weight
        acc = acc * old_weight[:, :, None] + v[:, None, :] * weight[:, :, None]
        maximum = new_max
    result = acc / mass[:, :, None]
    oo = (
        ((b * H + h) * G + g[None, :, None]) * MP * D
        + r[:, None, None] * D
        + d[None, None, :]
    )
    ll = ((b * H + h) * G + g[None, :]) * MP + r[:, None]
    store_mask = (r[:, None, None] < MP) & (d[None, None, :] < D)
    tl.store(OUT + oo, result, store_mask)
    tl.store(O32 + oo, result, store_mask)
    tl.store(L + ll, maximum + tl.log(mass), r[:, None] < MP)


@triton.jit
def _private_merge_bwd(
    Q,
    OA,
    LA,
    KS,
    VS,
    O32,
    L,
    DO,
    DQ,
    DAO,
    DLA,
    DKS,
    DVS,
    QS,
    OS,
    LS,
    DOS,
    KSS,
    VSS,
    M,
    MP,
    H: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BR: tl.constexpr,
    T: tl.constexpr,
    UNPADDED_PRIVATE: tl.constexpr = False,
):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    h, b = tl.program_id(1), tl.program_id(2)
    g, d = tl.arange(0, G), tl.arange(0, BD)
    valid = (r[:, None, None] < M) & (d[None, None, :] < D)
    qo = (
        b * QS[0]
        + h * QS[1]
        + g[None, :, None] * QS[2]
        + r[:, None, None] * QS[3]
        + d[None, None, :] * QS[4]
    )
    ao = (
        b * OS[0]
        + h * OS[1]
        + g[None, :, None] * OS[2]
        + r[:, None, None] * OS[3]
        + d[None, None, :] * OS[4]
    )
    lo = b * LS[0] + h * LS[1] + g[None, :] * LS[2] + r[:, None] * LS[3]
    go = (
        b * DOS[0]
        + h * DOS[1]
        + g[None, :, None] * DOS[2]
        + r[:, None, None] * DOS[3]
        + d[None, None, :] * DOS[4]
    )
    oo = (
        ((b * H + h) * G + g[None, :, None]) * MP * D
        + r[:, None, None] * D
        + d[None, None, :]
    )
    ll = ((b * H + h) * G + g[None, :]) * MP + r[:, None]
    q = tl.load(Q + qo, valid, 0).to(tl.float32)
    oa = tl.load(OA + ao, valid, 0).to(tl.float32)
    out = tl.load(O32 + oo, valid, 0)
    grad = tl.load(DO + go, valid, 0).to(tl.float32)
    la = tl.load(LA + lo, r[:, None] < M, 0)
    total_l = tl.load(L + ll, r[:, None] < M, 0)
    alpha = tl.exp(la - total_l)
    dao = alpha[:, :, None] * grad
    dla = alpha * tl.sum(grad * (oa - out), 2)
    dq = tl.full((BR, G, BD), 0.0, tl.float32)
    for j in tl.static_range(T):
        ko = (
            b * KSS[j][0]
            + h * KSS[j][1]
            + r[:, None] * KSS[j][2]
            + d[None, :] * KSS[j][3]
        )
        vo = (
            b * VSS[j][0]
            + h * VSS[j][1]
            + r[:, None] * VSS[j][2]
            + d[None, :] * VSS[j][3]
        )
        k = tl.load(KS[j] + ko, (r[:, None] < M) & (d[None, :] < D), 0).to(tl.float32)
        v = tl.load(VS[j] + vo, (r[:, None] < M) & (d[None, :] < D), 0).to(tl.float32)
        score = tl.sum(q * k[:, None, :], 2) * (D**-0.5)
        prob = tl.exp(score - total_l)
        ds = prob * tl.sum(grad * (v[:, None, :] - out), 2)
        dq += ds[:, :, None] * k[:, None, :] * (D**-0.5)
        # This program owns all query heads sharing the same private KV head.
        dk = tl.sum(ds[:, :, None] * q, 1) * (D**-0.5)
        dv = tl.sum(prob[:, :, None] * grad, 1)
        private_rows = M if UNPADDED_PRIVATE else MP
        po = (b * H + h) * private_rows * D + r[:, None] * D + d[None, :]
        pm = (r[:, None] < private_rows) & (d[None, :] < D)
        tl.store(DKS[j] + po, dk, pm)
        tl.store(DVS[j] + po, dv, pm)
    sm = (r[:, None, None] < MP) & (d[None, None, :] < D)
    tl.store(DQ + oo, dq, sm)
    tl.store(DAO + oo, dao, sm)
    tl.store(DLA + ll, dla, r[:, None] < MP)


class _PrivateMerge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, oa, la, m, block_rows, num_warps, *private):
        b, h, g, mp, d = q.shape
        depth = len(private) // 2
        assert depth > 0 and g == triton.next_power_of_2(g)
        ks, vs = private[:depth], private[depth:]
        ctx.unpadded_private = ks[0].shape[2] != mp
        out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        o32 = torch.empty(q.shape, device=q.device, dtype=torch.float32)
        l = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
        args = dict(
            QS=q.stride(),
            OS=oa.stride(),
            LS=la.stride(),
            KSS=tuple(x.stride() for x in ks),
            VSS=tuple(x.stride() for x in vs),
            M=m,
            MP=mp,
            H=h,
            G=g,
            D=d,
            BD=triton.next_power_of_2(d),
            BR=block_rows,
            T=depth,
            num_warps=num_warps,
        )
        grid = (triton.cdiv(mp, block_rows), h, b)
        _private_merge_fwd[grid](q, oa, la, ks, vs, out, o32, l, **args)
        ctx.save_for_backward(q, oa, la, o32, l, *private)
        ctx.args, ctx.grid = args, grid
        return out

    @staticmethod
    def backward(ctx, grad):
        q, oa, la, o32, l, *private = ctx.saved_tensors
        if getattr(ctx, "contiguous_output_gradient", False):
            # Dynamo's speculative backward cannot query symbolic grad strides.
            # This opt-in contract is shared by the joint region and its control.
            grad = grad.contiguous()
            h, g, mp, d = (ctx.args[k] for k in ("H", "G", "MP", "D"))
            grad_strides = (h * g * mp * d, g * mp * d, mp * d, d, 1)
        else:
            grad_strides = grad.stride()
        depth = len(private) // 2
        ks, vs = tuple(private[:depth]), tuple(private[depth:])
        dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        dao = torch.empty(oa.shape, device=oa.device, dtype=oa.dtype)
        dla = torch.empty(la.shape, device=la.device, dtype=la.dtype)
        dprivate = tuple(
            torch.empty(x.shape, device=x.device, dtype=x.dtype) for x in private
        )
        _private_merge_bwd[ctx.grid](
            q,
            oa,
            la,
            ks,
            vs,
            o32,
            l,
            grad,
            dq,
            dao,
            dla,
            dprivate[:depth],
            dprivate[depth:],
            DOS=grad_strides,
            UNPADDED_PRIVATE=ctx.unpadded_private,
            **ctx.args,
        )
        return dq, dao, dla, None, None, None, *dprivate


def private_merge(q, oa, la, m, *private, block_rows=4, num_warps=4):
    """Padded same-chain private attention and merge; first-order autograd only."""
    return _PrivateMerge.apply(q, oa, la, m, block_rows, num_warps, *private)


def split_attention_triton(
    q,
    k0,
    v0,
    positions,
    *diag_kv,
    row_fingerprint=None,
    block_rows=4,
    num_warps=4,
    absolute_positions_cpu=None,
    pad_private=True,
):
    """P2: retain prefix Flex; stream private keys and values inside one program."""
    from .llama3_eagle import _FLEX_ROW_BUCKET, _trimmed_attention_flex

    if not diag_kv:
        return _trimmed_attention_flex(
            q,
            k0,
            v0,
            positions,
            row_fingerprint=row_fingerprint,
            absolute_positions_cpu=absolute_positions_cpu,
        )
    b, h, g, m, d = q.shape
    mp = triton.cdiv(m, _FLEX_ROW_BUCKET) * _FLEX_ROW_BUCKET
    qp = F.pad(q, (0, 0, 0, mp - m)) if mp != m else q
    pos = F.pad(positions.reshape(-1), (0, mp - m))
    private = [
        F.pad(x, (0, 0, 0, mp - m)) if pad_private and mp != m else x for x in diag_kv
    ]
    oa, la = prefix_attention(
        qp.reshape(b, h * g, mp, d),
        k0,
        v0,
        pos,
        m,
        row_fingerprint,
        absolute_positions_cpu=absolute_positions_cpu,
    )
    out = private_merge(
        qp,
        oa.reshape(b, h, g, mp, d),
        la.reshape(b, h, g, mp),
        m,
        *private,
        block_rows=block_rows,
        num_warps=num_warps,
    )
    return out[..., :m, :]
