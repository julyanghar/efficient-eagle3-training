"""Compile the whole split-attention checkpoint; keep a matched eager control."""

import functools

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import AuxRequest, flex_attention
from torch.utils.checkpoint import (
    CheckpointPolicy,
    checkpoint,
    create_selective_checkpoint_contexts,
)

from . import flat_private_kernels as flat
from . import split_prefix_private_attention as split
from .llama3_eagle import _FLEX_ROW_BUCKET, _flex_trim_mask, _trimmed_attention_flex

_PUBLIC = torch.compile(flex_attention, dynamic=True)


class _CompilerLaunch:
    def __init__(self, native, flattened):
        self.native = native
        self.flattened = flattened
        self.names = native.arg_names

    def __getitem__(self, grid):
        if not torch.compiler.is_compiling():
            return self.native[grid]

        def launch(*args, **kwargs):
            values = dict(zip(self.names, args))
            values.update(kwargs)
            result = {}
            for name, value in values.items():
                if name in ("KS", "VS", "DKS", "DVS"):
                    for i in range(6):
                        result[f"{name}_{i}"] = value[i] if i < len(value) else value[0]
                elif name in ("QS", "OS", "LS", "DOS"):
                    for i in range(4 if name == "LS" else 5):
                        result[f"{name}_{i}"] = value[i]
                elif name in ("KSS", "VSS"):
                    for i in range(6):
                        for j in range(4):
                            result[f"{name}_{i}_{j}"] = (
                                value[i][j] if i < len(value) else 0
                            )
                else:
                    result[name] = value
            return self.flattened[grid](**result)

        return launch


def install_compiler_launches():
    if not isinstance(split._private_merge_fwd, _CompilerLaunch):
        split._private_merge_fwd = _CompilerLaunch(
            split._private_merge_fwd, flat.flat_fwd
        )
        split._private_merge_bwd = _CompilerLaunch(
            split._private_merge_bwd, flat.flat_bwd
        )


class _RegionPrivateMerge(split._PrivateMerge):
    @staticmethod
    def forward(ctx, *args):
        ctx.contiguous_output_gradient = True
        return split._PrivateMerge.forward(ctx, *args)


def _math_core(q, k0, v0, block_mask, pad_private, *private):
    for axis in (1, 2, 4):
        torch._dynamo.mark_static(q, axis)
    b, h, g, m, d = q.shape
    mp = ((m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET) * _FLEX_ROW_BUCKET
    qp = F.pad(q, (0, 0, 0, mp - m)) if mp != m else q
    pv = tuple(
        F.pad(x, (0, 0, 0, mp - m)) if pad_private and mp != m else x for x in private
    )
    # Distinct views preserve each argument's gradient contribution when the
    # same tensor is supplied more than once to the compiled custom Function.
    pv = tuple(x.view_as(x) for x in pv)
    options = None
    if q.dtype == torch.float32 and d >= 128:
        options = {"fwd_BLOCK_M": 32, "fwd_BLOCK_N": 32, "fwd_num_stages": 1}
    public = flex_attention if torch.compiler.is_compiling() else _PUBLIC
    oa, aux = public(
        qp.reshape(b, h * g, mp, d),
        k0,
        v0,
        block_mask=block_mask,
        enable_gqa=True,
        return_aux=AuxRequest(lse=True),
        kernel_options=options,
    )
    out = _RegionPrivateMerge.apply(
        qp,
        oa.reshape(b, h, g, mp, d),
        aux.lse.reshape(b, h, g, mp),
        m,
        2,
        4,
        *pv,
    )
    return out[..., :m, :]


def _recompute_policy(ctx, op, *args, **kwargs):
    return CheckpointPolicy.MUST_RECOMPUTE


_RECOMPUTE_CONTEXT = functools.partial(
    create_selective_checkpoint_contexts, _recompute_policy
)


def _checkpoint_region(q, k0, v0, block_mask, pad_private, *private):
    if torch.compiler.is_compiling():
        return checkpoint(
            _math_core,
            q,
            k0,
            v0,
            block_mask,
            pad_private,
            *private,
            use_reentrant=False,
            context_fn=_RECOMPUTE_CONTEXT,
        )
    return checkpoint(
        _math_core, q, k0, v0, block_mask, pad_private, *private, use_reentrant=False
    )


class JointAttention:
    def __init__(self, compiled, pad_private=True, cpu_metadata=True):
        install_compiler_launches()
        self.pad_private = pad_private
        self.cpu_metadata = cpu_metadata
        self.region = (
            torch.compile(_checkpoint_region, fullgraph=True, dynamic=True)
            if compiled
            else _checkpoint_region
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
                absolute_positions_cpu=(
                    absolute_positions_cpu if self.cpu_metadata else None
                ),
                use_reentrant=False,
            )
        m = q.shape[-2]
        mp = ((m + _FLEX_ROW_BUCKET - 1) // _FLEX_ROW_BUCKET) * _FLEX_ROW_BUCKET
        pos = F.pad(positions.reshape(-1), (0, mp - m))
        mask = _flex_trim_mask(
            pos,
            m,
            mp,
            k0.shape[-2],
            0,
            q.device,
            row_fingerprint=row_fingerprint,
            absolute_positions_cpu=(
                absolute_positions_cpu if self.cpu_metadata else None
            ),
        )
        return self.region(q, k0, v0, mask, self.pad_private, *private)

    def close(self):
        pass
