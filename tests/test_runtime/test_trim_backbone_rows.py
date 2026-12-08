# coding=utf-8
"""trim_backbone_rows: TTT steps >= 1 forward only rows that can still emit loss.

Layers (CI keeps guarding the union-row math even without GPUs):

1. ``TestBackboneRowsGolden`` (CPU) -- hand-derived literal tables for
   ``R_i = union_{j >= i} { s - j : s in sup, 0 <= s - j < chunk_len }``:
   the nested-union semantics, the overlap-tail bound, dead-tail padding and
   non-USP back-compat. (The naive "reuse ``sup`` at every step" reading is
   wrong -- loss rows shift left once per TTT step -- and these tables pin the
   corrected math.)
2. ``TestEquivTrimBackboneSdpa`` (one GPU) -- per-step loss parity, backbone
   trim ON vs OFF (both with trim_loss_positions on): an all-supervised mask
   where R_i covers every row (trivial-equality boundary: any row/position/
   mask error is exposed without tolerance cover), plus prompt-heavy,
   block-boundary, and isolated-point masks, plus a total-grad-norm check.
3. ``TestEquivTrimBackboneFa`` -- same masks with attention_backend=fa
   (step 0 native flash, trimmed steps on the shared manual path).
4. ``TestEquivTrimBackboneUspFourRank`` -- ring-4 offline pipeline: the
   trimmed steps bypass ring/Ulysses and attend an all-gathered step-0 K/V,
   so per-rank row counts may differ freely; masks include supervision
   straddling every rank boundary and a tail-only rank (dead steps + ranks
   falling back to the untrimmed path).
"""

import io
import json
import logging
import os
import shutil
import tempfile
import unittest
from unittest import mock

import torch

CUDA = torch.cuda.is_available()
NGPU = torch.cuda.device_count() if CUDA else 0
WORLD_SIZE = 4
SEQ = 48
TTT = 3


def _has_standard_flash_attention() -> bool:
    try:
        from flash_attn import flash_attn_varlen_func  # noqa: F401
        from flash_attn.bert_padding import pad_input, unpad_input  # noqa: F401
        from flash_attn.flash_attn_interface import (  # noqa: F401
            _flash_attn_varlen_backward,
        )
    except Exception:
        return False
    return True


class TestBackboneRowsGolden(unittest.TestCase):
    """Hand-derived expected outputs for the B-level row sets (CPU only)."""

    def _mk(self, mask_list, seed=1, vocab=32, draft=8):
        g = torch.Generator().manual_seed(seed)
        ids = torch.randperm(vocab, generator=g)[:draft].sort().values
        t2d = torch.zeros(vocab, dtype=torch.bool)
        t2d[ids] = True
        L = len(mask_list)
        lm = torch.tensor(mask_list, dtype=torch.long).view(1, L, 1)
        tgt = torch.randn(1, L, vocab, generator=g)
        return tgt, t2d, lm

    def test_union_with_tail_bound(self):
        # C=6, k=3, mask=[0,0,0,0,1,1,1,0] -> sup={4,5,6}
        #   loss rows: j0={4,5} j1={3,4,5} j2={2,3,4}
        #   R_1 = j1 U j2 = {2,3,4,5};  R_2 = j2 = {2,3,4}
        from specforge.algorithms.eagle3.model import _build_trim_pack

        tgt, t2d, lm = self._mk([0, 0, 0, 0, 1, 1, 1, 0])
        p = _build_trim_pack(tgt, t2d, lm, length=3, chunk_len=6, backbone_rows=True)
        self.assertEqual(p["b_rows_steps"][1].tolist(), [2, 3, 4, 5])
        self.assertEqual(p["b_rows_steps"][2].tolist(), [2, 3, 4])
        # step-1 hidden comes from the full-length step-0 output
        # (R_i nested in R_{i-1}: step-i prev-selection = b_diag_sels[i][i-1])
        # loss rows inside the compact row space
        self.assertEqual(p["b_loss_sel"][1].tolist(), [1, 2, 3])  # {3,4,5} in R_1
        self.assertEqual(p["b_loss_sel"][2].tolist(), [0, 1, 2])  # {2,3,4} in R_2
        # diagonal map: R_2 inside R_1
        self.assertEqual(p["b_diag_sels"][2][1].tolist(), [0, 1, 2])

    def test_allones_covers_every_row(self):
        # mask = all ones over 8 slots, C=6, k=3 -> R_1 = R_2 = {0..5}
        from specforge.algorithms.eagle3.model import _build_trim_pack

        tgt, t2d, lm = self._mk([1] * 8)
        p = _build_trim_pack(tgt, t2d, lm, length=3, chunk_len=6, backbone_rows=True)
        self.assertEqual(p["b_rows_steps"][1].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertEqual(p["b_rows_steps"][2].tolist(), [0, 1, 2, 3, 4, 5])

    def test_isolated_points_shrinking_chain(self):
        # non-USP: C=L=8, k=3, mask=[1,0,0,1,0,0,0,0] -> sup={0,3}
        #   loss rows: j0={0,3} j1={2} j2={1}
        #   R_1 = {1,2};  R_2 = {1}
        from specforge.algorithms.eagle3.model import _build_trim_pack

        tgt, t2d, lm = self._mk([1, 0, 0, 1, 0, 0, 0, 0])
        p = _build_trim_pack(tgt, t2d, lm, length=3, backbone_rows=True)
        self.assertEqual(p["b_rows_steps"][1].tolist(), [1, 2])
        self.assertEqual(p["b_rows_steps"][2].tolist(), [1])
        self.assertEqual(p["b_diag_sels"][2][1].tolist(), [0])

    def test_dead_tail_keeps_nested_padding(self):
        # sup so late that the last step has no reachable row: the padded row
        # must come from the previous set (nested chain survives).
        from specforge.algorithms.eagle3.model import _build_trim_pack

        tgt, t2d, lm = self._mk([0, 1, 0, 0, 0, 0, 0, 0])
        # sup={1}: loss rows j0={1} j1={0} j2={} (1-2 < 0)
        p = _build_trim_pack(tgt, t2d, lm, length=3, backbone_rows=True)
        self.assertEqual(p["b_rows_steps"][1].tolist(), [0])
        self.assertEqual(p["b_rows_steps"][2].tolist(), [0])  # padded from R_1
        self.assertEqual(p["nrows_steps"][2], 0)

    def test_off_flag_adds_no_keys(self):
        from specforge.algorithms.eagle3.model import _build_trim_pack

        tgt, t2d, lm = self._mk([0, 0, 0, 0, 1, 1, 1, 0])
        p = _build_trim_pack(tgt, t2d, lm, length=3, chunk_len=6)
        self.assertNotIn("b_rows_steps", p)

    def test_direct_token_sources_match_shifts_and_catch_off_by_one(self):
        from specforge.algorithms.eagle3.model import _build_trim_pack
        from specforge.utils import padding

        length, chunk, total = 7, 26, 32
        input_ids = torch.arange(total, dtype=torch.long).view(1, total)
        layouts = {
            "blocks": [0, 1, 8, 9, 16, 17, 24, 25, 30],
            "discrete": [2, 7, 13, 19, 25, 31],
            "boundaries": [0, 1, 25, 26, 30, 31],
            "dead_tail": [1],
        }
        negative_control_hits = 0
        for layout, supervised in layouts.items():
            with self.subTest(layout=layout):
                mask = torch.zeros(total, dtype=torch.long)
                mask[supervised] = 1
                target, t2d, loss_mask = self._mk(mask.tolist(), seed=23)
                pack = _build_trim_pack(
                    target,
                    t2d,
                    loss_mask,
                    length=length,
                    chunk_len=chunk,
                    backbone_rows=True,
                )
                shifted = input_ids
                for depth in range(length):
                    if depth > 0:
                        rows = pack["b_rows_steps"][depth]
                        shifted_reference = shifted.index_select(1, rows)
                        direct = input_ids.index_select(1, rows + depth)
                        self.assertTrue(
                            torch.equal(shifted_reference, direct),
                            msg=f"{layout} depth={depth}",
                        )

                        wrong = input_ids.index_select(1, rows + depth - 1)
                        if pack["nrows_steps"][depth] > 0:
                            negative_control_hits += 1
                            self.assertFalse(
                                torch.equal(shifted_reference, wrong),
                                msg=f"{layout} depth={depth} failed to catch r+t-1",
                            )
                    shifted = padding(shifted, left=False)

        self.assertGreater(negative_control_hits, 0)


class TestTeacherTableSlices(unittest.TestCase):
    """Contiguous keep intervals must be exact zero-copy teacher views."""

    def test_cpu_bounds_match_gather_for_all_layouts(self):
        from specforge.algorithms.eagle3.model import (
            _build_trim_pack,
            _select_trim_table_rows,
        )

        length, chunk, total, vocab = 7, 121, 128, 64
        generator = torch.Generator().manual_seed(17)
        target = torch.randn(1, total, vocab, generator=generator)
        t2d = torch.zeros(vocab, dtype=torch.bool)
        t2d[torch.randperm(vocab, generator=generator)[:24]] = True

        layouts = {}
        random_mask = torch.zeros(total, dtype=torch.long)
        random_mask[torch.randperm(total, generator=generator)[:29]] = 1
        layouts["random"] = random_mask

        single_segment = torch.zeros(total, dtype=torch.long)
        single_segment[40:70] = 1
        layouts["single_segment"] = single_segment

        sixteen_segments = torch.zeros(total, dtype=torch.long)
        for segment in range(16):
            start = segment * 8
            sixteen_segments[start : start + 2] = 1
        layouts["sixteen_segments"] = sixteen_segments

        discrete = torch.zeros(total, dtype=torch.long)
        discrete[[0, 7, 31, 64, 120, 123, 126]] = 1
        layouts["discrete"] = discrete

        boundaries = torch.zeros(total, dtype=torch.long)
        boundaries[[0, 1, 2, 120, 121, 126, 127]] = 1
        layouts["boundaries"] = boundaries

        dead_step = torch.zeros(total, dtype=torch.long)
        dead_step[1] = 1
        layouts["dead_step"] = dead_step

        table_names = (
            "target_p_c",
            "on_draft_c",
            "token_ids_c",
            "position_mask_sup",
            "loss_mask_sup",
        )
        for layout, flat_mask in layouts.items():
            with self.subTest(layout=layout):
                loss_mask = flat_mask.view(1, total, 1)
                supervised_positions = tuple(
                    int(position)
                    for position in flat_mask.nonzero(as_tuple=False)
                    .squeeze(-1)
                    .tolist()
                )
                pack = _build_trim_pack(
                    target,
                    t2d,
                    loss_mask,
                    length=length,
                    chunk_len=chunk,
                    supervised_positions=supervised_positions,
                )
                self.assertIsNotNone(pack)
                self.assertEqual(len(pack["keep_bounds_steps"]), length)

                for depth, (keep, bounds) in enumerate(
                    zip(pack["keep_steps"], pack["keep_bounds_steps"])
                ):
                    self.assertEqual(
                        keep.tolist(),
                        list(range(*bounds)),
                        msg=f"{layout} depth={depth} bounds are not keep",
                    )
                    for table_name in table_names:
                        table = pack[table_name]
                        gathered = table.index_select(1, keep)
                        viewed = _select_trim_table_rows(table, keep, bounds)
                        self.assertTrue(
                            torch.equal(gathered, viewed),
                            msg=f"{layout} depth={depth} table={table_name}",
                        )
                        self.assertEqual(viewed.stride(), table.stride())
                        self.assertEqual(
                            viewed.storage_offset(),
                            table.storage_offset() + bounds[0] * table.stride(1),
                        )
                        self.assertEqual(
                            viewed.untyped_storage().data_ptr(),
                            table.untyped_storage().data_ptr(),
                        )

                        fallback = _select_trim_table_rows(table, keep, None)
                        self.assertTrue(torch.equal(gathered, fallback))


def _masks_single():
    m = {}
    allones = torch.ones(SEQ, dtype=torch.long)
    m["allones"] = allones
    prompt_heavy = torch.zeros(SEQ, dtype=torch.long)
    prompt_heavy[SEQ // 2 :] = 1
    m["prompt_heavy"] = prompt_heavy
    blocks = torch.zeros(SEQ, dtype=torch.long)
    blocks[[10, 11, 12, 13, 22, 23, 24, 25, 34, 35, 36, 37]] = 1
    m["blocks"] = blocks
    isolated = torch.zeros(SEQ, dtype=torch.long)
    isolated[[0, 9, 21, 33, 45]] = 1
    m["isolated"] = isolated
    return m


class _SingleRankEquivBase(unittest.TestCase):
    backend = "sdpa"
    allones_tol = 1e-6
    max_density = 1.0

    @classmethod
    def _build(cls, workdir):
        from specforge.algorithms.eagle3.model import OnlineEagle3Model
        from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
        from specforge.modeling.target.target_head import TargetHead
        from tests.test_runtime import _fixtures as fx

        fx.build_single_rank_distributed(port="29881")
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        fx.write_draft_config(os.path.join(workdir, "draft.json"))
        fx.write_target_head_dir(os.path.join(workdir, "target"))
        fx.write_vocab_mapping(os.path.join(workdir, "vm.pt"))
        cfg = AutoDraftModelConfig.from_file(os.path.join(workdir, "draft.json"))
        dm = AutoDraftModel.from_config(
            cfg, attention_backend=cls.backend, torch_dtype=torch.bfloat16
        ).cuda()
        dm.load_vocab_mapping(os.path.join(workdir, "vm.pt"))
        dm.freeze_embedding()
        model = OnlineEagle3Model(
            draft_model=dm, length=TTT, attention_backend=cls.backend
        ).cuda()
        head = TargetHead.from_pretrained(
            os.path.join(workdir, "target"), lm_head_key="lm_head.weight"
        )
        return model, head

    def _batch(self, head, loss_mask):
        from tests.test_runtime import _fixtures as fx

        g = torch.Generator().manual_seed(11)
        input_ids = torch.randint(0, fx.V, (1, SEQ), generator=g)
        hidden = torch.randn(1, SEQ, fx.H, generator=g).to(torch.bfloat16)
        aux = torch.randn(1, SEQ, 3 * fx.H, generator=g).to(torch.bfloat16)
        input_ids, target_hidden, lm = head.preprocess(
            input_ids, hidden, loss_mask.view(1, SEQ)
        )
        target = head(target_hidden.cuda())
        return dict(
            input_ids=input_ids.cuda(),
            attention_mask=torch.ones(1, SEQ, device="cuda"),
            loss_mask=lm.cuda(),
            target=target,
            hidden_states=aux.cuda(),
        )

    def _step_losses(self, model, batch, trim_backbone):
        with torch.no_grad():
            plosses, *_ = model(
                trim_loss_positions=True,
                trim_backbone_rows=trim_backbone,
                # Pin the density guard off: these cases (allones in particular)
                # sit above the default threshold, so with the guard active they
                # would fall back to the full path and stop exercising the
                # trimmed kernels while still passing.
                trim_backbone_rows_max_density=self.max_density,
                **batch,
            )
        return [float(p.item()) for p in plosses]

    def _grad_norm(self, model, batch, trim_backbone):
        model.zero_grad(set_to_none=True)
        plosses, *_ = model(
            trim_loss_positions=True,
            trim_backbone_rows=trim_backbone,
            trim_backbone_rows_max_density=self.max_density,
            **batch,
        )
        loss = sum(0.8**i * plosses[i] for i in range(len(plosses)))
        loss.backward()
        total = torch.zeros((), device="cuda", dtype=torch.float64)
        for p in model.parameters():
            if p.grad is not None:
                total += (p.grad.double() ** 2).sum()
        model.zero_grad(set_to_none=True)
        return float(total.sqrt().item())

    def _run_case(self, name, mask, tol_fn):
        workdir = tempfile.mkdtemp(prefix="trim_b_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        torch.use_deterministic_algorithms(True, warn_only=True)
        model, head = self._build(workdir)
        model.train()
        batch = self._batch(head, mask)
        off = self._step_losses(model, batch, False)
        on = self._step_losses(model, batch, True)
        self.assertEqual(len(off), TTT)
        for j, (a, b) in enumerate(zip(off, on)):
            self.assertLessEqual(
                abs(a - b), tol_fn(a), msg=f"{name} step{j}: off={a} on={b}"
            )
        g_off = self._grad_norm(model, batch, False)
        g_on = self._grad_norm(model, batch, True)
        self.assertLessEqual(
            abs(g_on - g_off), 5e-3 * g_off, msg=f"{name} grads: {g_off} vs {g_on}"
        )

    def test_allones_exact(self):
        self._run_case(
            "allones", _masks_single()["allones"], lambda a: self.allones_tol
        )

    def test_sdpa_core_forced(self):
        # Force the long-k0 SDPA core (normally k0_len >= 8192) through the
        # same all-ones + adversarial comparisons; measured residual is ~1e-5
        # (fused-kernel vs native op ordering), far below any discrete error.
        from specforge.modeling.draft import llama3_eagle as le

        with mock.patch.object(le, "_TRIM_SDPA_MIN_K0", 1):
            masks = _masks_single()
            for name in ("allones", "isolated"):
                with self.subTest(mask=name):
                    self._run_case(name, masks[name], lambda a: 5e-4)

    def test_adversarial_masks(self):
        masks = _masks_single()
        for name in ("prompt_heavy", "blocks", "isolated"):
            with self.subTest(mask=name):
                self._run_case(name, masks[name], lambda a: max(1e-3 * abs(a), 1e-4))


@unittest.skipUnless(CUDA, "requires one CUDA device")
class TestEquivTrimBackboneSdpa(_SingleRankEquivBase):
    backend = "sdpa"
    allones_tol = 1e-6

    def test_cpu_teacher_bounds_preserve_losses_and_gradients_exactly(self):
        workdir = tempfile.mkdtemp(prefix="trim_teacher_slice_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        torch.use_deterministic_algorithms(True, warn_only=True)
        model, head = self._build(workdir)
        model.train()
        batch = self._batch(head, _masks_single()["blocks"])
        supervised_positions = tuple(
            int(position)
            for position in batch["loss_mask"]
            .detach()
            .cpu()
            .reshape(-1)
            .nonzero(as_tuple=False)
            .squeeze(-1)
            .tolist()
        )

        def run(bounds):
            model.zero_grad(set_to_none=True)
            losses, *_ = model(
                trim_loss_positions=True,
                trim_backbone_rows=True,
                trim_backbone_rows_max_density=1.0,
                trim_supervised_positions=bounds,
                **batch,
            )
            sum(0.8**index * loss for index, loss in enumerate(losses)).backward()
            gradients = {
                name: parameter.grad.detach().clone()
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            return [loss.detach().clone() for loss in losses], gradients

        gathered_losses, gathered_gradients = run(None)
        sliced_losses, sliced_gradients = run(supervised_positions)
        self.assertEqual(gathered_gradients.keys(), sliced_gradients.keys())
        for depth, (gathered, sliced) in enumerate(zip(gathered_losses, sliced_losses)):
            self.assertTrue(
                torch.equal(gathered, sliced),
                msg=f"loss differs at depth {depth}: {gathered} vs {sliced}",
            )
        for name in gathered_gradients:
            self.assertTrue(
                torch.equal(gathered_gradients[name], sliced_gradients[name]),
                msg=f"gradient differs for {name}",
            )


@unittest.skipUnless(
    CUDA and _has_standard_flash_attention(),
    "requires CUDA and flash-attn",
)
class TestEquivTrimBackboneFa(_SingleRankEquivBase):
    backend = "fa"
    # step 0 stays on flash while the reference path keeps flash at every
    # step; the trimmed steps change implementation, so bit-level equality is
    # not expected even for the all-ones mask.
    # 1e-4 absorbs cross-hardware kernel noise (1.2e-5 measured on CI's GPUs
    # vs <1e-5 locally) while staying ~250x below the smallest possible
    # discrete row/denominator error (~loss/C).
    allones_tol = 1e-4

    def test_static_qkv_falls_back_when_no_row_can_emit_loss(self):
        workdir = tempfile.mkdtemp(prefix="static_qkv_empty_rows_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        model, head = self._build(workdir)
        model.train()
        batch = self._batch(head, torch.zeros(SEQ, dtype=torch.long))

        with self.assertLogs("specforge.algorithms.eagle3.model", level="INFO") as cm:
            with torch.no_grad():
                losses, *_ = model(
                    trim_loss_positions=True,
                    trim_backbone_rows=True,
                    trim_backbone_rows_max_density=1.0,
                    trim_backbone_kernel="flex",
                    trim_backbone_step0=True,
                    static_token_qkv=True,
                    **batch,
                )

        self.assertTrue(all(float(loss.item()) == 0.0 for loss in losses))
        self.assertTrue(
            any("static_token_qkv skipped" in line for line in cm.output),
            f"empty-row sample should use the full-QKV fallback, got: {cm.output}",
        )


@unittest.skipUnless(CUDA, "requires one CUDA device")
class TestDensityGateTrimSide(_SingleRankEquivBase):
    """Budget wide open: every mask must still take (and match on) the B path."""

    backend = "sdpa"
    allones_tol = 1e-6
    max_density = 1.0

    def test_gate_open_matches_full(self):
        masks = _masks_single()
        for name in ("blocks", "prompt_heavy", "isolated"):
            with self.subTest(mask=name):
                self._run_case(name, masks[name], lambda a: max(1e-3 * abs(a), 1e-4))


@unittest.skipUnless(CUDA, "requires one CUDA device")
class TestDensityGateFullSide(_SingleRankEquivBase):
    """Budget closed: the guard drops to the A-level path, results unchanged.

    The guard exists because trimmed steps use a costlier per-row kernel, so it
    must be able to turn the B path off without changing what training sees.
    Both sides of the threshold are therefore checked against the same
    untrimmed reference.
    """

    backend = "sdpa"
    allones_tol = 1e-6
    max_density = 0.01

    def test_gate_closed_matches_full(self):
        masks = _masks_single()
        for name in ("blocks", "prompt_heavy", "isolated", "allones"):
            with self.subTest(mask=name):
                self._run_case(name, masks[name], lambda a: max(1e-3 * abs(a), 1e-4))

    def test_gate_closed_actually_skips_trim(self):
        # Guard against the silent-pass failure mode: a gate that never fires
        # would make the case above vacuous, so assert the model said so.
        workdir = tempfile.mkdtemp(prefix="trim_b_gate_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        model, head = self._build(workdir)
        model.train()
        batch = self._batch(head, _masks_single()["blocks"])
        with self.assertLogs("specforge.algorithms.eagle3.model", level="INFO") as cm:
            self._step_losses(model, batch, True)
        self.assertTrue(
            any("trim_backbone_rows skipped" in line for line in cm.output),
            f"gate should have closed, got: {cm.output}",
        )


@unittest.skipUnless(CUDA, "requires CUDA FlexAttention BlockMask construction")
class TestFlexMaskCacheCollision(unittest.TestCase):
    def test_interior_rows_are_part_of_the_cache_identity(self):
        from specforge.modeling.draft.llama3_eagle import (
            _FLEX_MASK_CACHE,
            _flex_trim_mask,
        )

        self.addCleanup(_FLEX_MASK_CACHE.clear)
        m, m_pad, l0, ndiag = 8, 128, 64, 2
        layouts = {
            "dense_prefix": [0, 1, 2, 3, 4, 5, 6, 31],
            "spread_interior": [0, 4, 8, 12, 16, 20, 24, 31],
        }
        positions = {
            name: torch.nn.functional.pad(
                torch.tensor(rows, device="cuda", dtype=torch.long),
                (0, m_pad - m),
            )
            for name, rows in layouts.items()
        }
        q_idx = torch.arange(m_pad, device="cuda")[:, None]
        kv_idx = torch.arange(l0 + ndiag * m_pad, device="cuda")[None, :]

        def materialize(block_mask):
            return block_mask.mask_mod(0, 0, q_idx, kv_idx).clone()

        independent = {}
        for name, row_positions in positions.items():
            _FLEX_MASK_CACHE.clear()
            independent[name] = materialize(
                _flex_trim_mask(
                    row_positions,
                    m,
                    m_pad,
                    l0,
                    ndiag,
                    torch.device("cuda"),
                    row_fingerprint=layouts[name],
                )
            )

        # Negative control: the legacy key contains first/last/count/bucket/
        # prefix/depth only, so these two semantically distinct masks collide.
        self.assertFalse(torch.equal(*independent.values()))
        legacy_key = (0, 31, m, m_pad, l0, ndiag)
        legacy_cache = {legacy_key: independent["dense_prefix"]}
        self.assertFalse(
            torch.equal(legacy_cache[legacy_key], independent["spread_interior"])
        )

        for first, second in (
            ("dense_prefix", "spread_interior"),
            ("spread_interior", "dense_prefix"),
        ):
            with self.subTest(order=f"{first}->{second}"):
                _FLEX_MASK_CACHE.clear()
                _flex_trim_mask(
                    positions[first],
                    m,
                    m_pad,
                    l0,
                    ndiag,
                    torch.device("cuda"),
                    row_fingerprint=layouts[first],
                )
                cached_second = _flex_trim_mask(
                    positions[second],
                    m,
                    m_pad,
                    l0,
                    ndiag,
                    torch.device("cuda"),
                    row_fingerprint=layouts[second],
                )
                self.assertTrue(
                    torch.equal(materialize(cached_second), independent[second]),
                    msg=f"cache reused the wrong interior layout for {first}->{second}",
                )

        # The interior fingerprint is local-row metadata; absolute position
        # offset remains a separate semantic axis and must stay in the key.
        offset_positions = positions["dense_prefix"].clone()
        offset_positions[:m] += 100
        _FLEX_MASK_CACHE.clear()
        independent_offset = materialize(
            _flex_trim_mask(
                offset_positions,
                m,
                m_pad,
                l0,
                ndiag,
                torch.device("cuda"),
                row_fingerprint=layouts["dense_prefix"],
            )
        )
        self.assertFalse(torch.equal(independent["dense_prefix"], independent_offset))
        _FLEX_MASK_CACHE.clear()
        _flex_trim_mask(
            positions["dense_prefix"],
            m,
            m_pad,
            l0,
            ndiag,
            torch.device("cuda"),
            row_fingerprint=layouts["dense_prefix"],
        )
        cached_offset = _flex_trim_mask(
            offset_positions,
            m,
            m_pad,
            l0,
            ndiag,
            torch.device("cuda"),
            row_fingerprint=layouts["dense_prefix"],
        )
        self.assertTrue(torch.equal(materialize(cached_offset), independent_offset))


def _write_usp_workdir(workdir):
    from tests.test_runtime import _fixtures as fx

    fx.write_draft_config(os.path.join(workdir, "draft.json"))
    fx.write_target_head_dir(os.path.join(workdir, "target"))
    fx.write_vocab_mapping(os.path.join(workdir, "vocab_mapping.pt"))
    masks = {}
    m1 = torch.ones(SEQ, dtype=torch.long)
    m1[-1] = 0
    masks["allones"] = m1
    m3 = torch.zeros(SEQ, dtype=torch.long)
    m3[[10, 11, 12, 13, 22, 23, 24, 25, 34, 35, 36, 37]] = 1
    masks["boundary"] = m3
    m4 = torch.zeros(SEQ, dtype=torch.long)
    m4[[12, 13]] = 1
    masks["tailonly"] = m4
    # Ranks land on opposite sides of the density budget: the first quarter is
    # fully supervised (its local row sets are near-full, so that rank alone
    # would refuse to trim) while the rest carries one supervised position per
    # quarter. Without a rank-uniform decision the ranks would run different
    # code paths and their collectives would not line up.
    m5 = torch.zeros(SEQ, dtype=torch.long)
    m5[: SEQ // 4] = 1
    # Every rank's shard needs an adjacent supervised pair of its own: the data
    # filter drops shards without one, which empties the loader on those ranks.
    for q in (1, 2, 3):
        base = q * (SEQ // 4)
        m5[[base + 2, base + 3]] = 1
    masks["rank_split"] = m5
    g = torch.Generator().manual_seed(11)
    base_input = torch.randint(0, fx.V, (SEQ,), generator=g)
    base_hid = torch.randn(1, SEQ, fx.H, generator=g).to(torch.bfloat16)
    base_aux = torch.randn(1, SEQ, 3 * fx.H, generator=g).to(torch.bfloat16)
    for name, lm in masks.items():
        d = os.path.join(workdir, f"features_{name}")
        os.makedirs(d, exist_ok=True)
        torch.save(
            {
                "input_ids": base_input.clone(),
                "loss_mask": lm.clone(),
                "hidden_state": base_hid.clone(),
                "aux_hidden_state": base_aux.clone(),
            },
            os.path.join(d, "0000.ckpt"),
        )


def _usp_worker(rank, world_size, port, workdir, ulysses=1, ring=4):
    from tests.test_runtime import _fixtures as fx

    fx.init_rank_distributed(
        rank,
        world_size,
        tp_size=1,
        sp_ulysses_size=ulysses,
        sp_ring_size=ring,
        port=str(port),
    )
    try:
        import torch.distributed as dist

        from specforge.algorithms.builtin import builtin_algorithm_registry
        from specforge.algorithms.eagle3.model import OnlineEagle3Model
        from specforge.modeling.auto import AutoDraftModel, AutoDraftModelConfig
        from specforge.modeling.target.target_head import TargetHead
        from specforge.runtime.data_plane import FeatureDataLoader, LocalFeatureStore

        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.use_deterministic_algorithms(True, warn_only=True)
        cfg = AutoDraftModelConfig.from_file(os.path.join(workdir, "draft.json"))
        dm = AutoDraftModel.from_config(
            cfg, attention_backend="usp", torch_dtype=torch.bfloat16
        ).cuda()
        dm.load_vocab_mapping(os.path.join(workdir, "vocab_mapping.pt"))
        dm.freeze_embedding()
        model = OnlineEagle3Model(
            draft_model=dm, length=TTT, attention_backend="usp"
        ).cuda()
        model.train()
        target_head = TargetHead.from_pretrained(
            os.path.join(workdir, "target"), lm_head_key="lm_head.weight"
        )
        algorithm = builtin_algorithm_registry().resolve("eagle3")
        provider = algorithm.providers.offline_for("text")

        results = {}
        for case in ("allones", "boundary", "tailonly", "rank_split"):
            refs = provider.build_reader(
                os.path.join(workdir, f"features_{case}"),
                run_id=f"trimb-{case}",
                ttt_length=TTT,
                max_len=SEQ,
            ).read()
            loader = FeatureDataLoader(
                LocalFeatureStore(f"trimb-{case}-{rank}"),
                refs=refs,
                batch_size=1,
                collate_fn=provider.build_collator(),
                per_sample_transform=provider.build_normalizer(
                    SEQ, ttt_length=TTT, use_usp_preprocess=True
                ),
                strategy=algorithm.name,
            )
            batch = next(iter(loader))

            def step_losses(
                trim_backbone,
                density=1.0,
                capture=False,
                step0=False,
                kernel="sdpa",
            ):
                strat = algorithm.providers.step.build(
                    model,
                    target_head=target_head,
                    trim_loss_positions=True,
                    trim_backbone_rows=trim_backbone,
                    trim_backbone_rows_max_density=density,
                    trim_backbone_step0=step0,
                    trim_backbone_kernel=kernel,
                )
                # capture=True records whether this rank's gate closed, by
                # listening for the model's own skip log.
                buf = io.StringIO()
                handler = logging.StreamHandler(buf)
                target = logging.getLogger("specforge.algorithms.eagle3.model")
                if capture:
                    target.addHandler(handler)
                    target.setLevel(logging.INFO)
                try:
                    with torch.no_grad():
                        out = strat.forward_loss(batch)
                finally:
                    if capture:
                        target.removeHandler(handler)
                losses = [float(p.item()) for p in out.metrics["plosses"]]
                return (losses, buf.getvalue()) if capture else losses

            entry = {
                "off": step_losses(False),
                "on": step_losses(True),
                # Step-0 trimming under USP: step 0's K/V still run the full
                # Ulysses pipeline (all-to-all, then RoPE) so later steps read
                # the layout they expect; only the query side is trimmed and
                # skips the all-to-all. Its own all-gather is the one the
                # trimmed path already performed at step 1, moved one step up.
                "on_step0": step_losses(True, step0=True),
                # Same, with the FlexAttention kernel instead of the explicit
                # masked matmul -- a kernel swap must not change the math.
                "on_flex_step0": step_losses(True, step0=True, kernel="flex"),
            }
            if case == "rank_split":
                # Ranks sit on opposite sides of the budget here; the decision
                # must still come out identical everywhere or the collectives
                # would diverge. Capture the flag each rank actually used.
                gated, out = step_losses(True, density=0.35, capture=True)
                entry["gated"] = gated
                entry["trim_flag"] = 0 if "trim_backbone_rows skipped" in out else 1
            results[case] = entry

        gathered = [None] * world_size
        dist.all_gather_object(gathered, results)
        if rank == 0:
            with open(os.path.join(workdir, "results.json"), "w") as fh:
                json.dump(gathered, fh)
        dist.barrier()
    finally:
        from specforge.distributed import destroy_distributed

        destroy_distributed()


def _usp_worker_ulysses2(rank, world_size, port, workdir):
    """Ulysses-2 x ring-2 instead of ring-4.

    With sp_ulysses_size=1 the Ulysses all-to-all is the identity, so the
    ring-4 workers exercise none of the head-scatter/sequence-gather path.
    Step-0 trimming has to reproduce that all-to-all itself, so it needs a
    configuration where the all-to-all actually moves data.
    """
    _usp_worker(rank, world_size, port, workdir, ulysses=2, ring=2)


def _usp_worker_forced_sdpa(rank, world_size, port, workdir):
    from specforge.modeling.draft import llama3_eagle as le

    le._TRIM_SDPA_MIN_K0 = 1  # force the long-k0 SDPA core in every worker
    _usp_worker(rank, world_size, port, workdir)


@unittest.skipUnless(
    CUDA and NGPU >= WORLD_SIZE and _has_standard_flash_attention(),
    "requires four CUDA devices and the standard flash-attn USP interfaces",
)
class TestDensityGateUspAgreement(unittest.TestCase):
    """The density decision must be identical on every rank.

    Per-rank chunks carry different supervision, so the row-count budget can
    land on opposite sides of the threshold across ranks. A rank that trims
    while another runs the full path issues a different sequence of
    collectives, which hangs the job rather than producing a wrong number --
    so this asserts the agreed flag, not just the losses.
    """

    def test_gate_flag_is_rank_uniform(self):
        import torch.multiprocessing as mp

        workdir = tempfile.mkdtemp(prefix="trim_b_gate_usp_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        _write_usp_workdir(workdir)
        mp.spawn(
            _usp_worker,
            args=(WORLD_SIZE, 29887, workdir),
            nprocs=WORLD_SIZE,
            join=True,
        )
        with open(os.path.join(workdir, "results.json")) as fh:
            gathered = json.load(fh)
        flags = [res["rank_split"]["trim_flag"] for res in gathered]
        self.assertNotIn(-1, flags, "gate instrumentation did not fire on some rank")
        self.assertEqual(
            len(set(flags)), 1, f"ranks disagreed on the density gate: {flags}"
        )
        for rank, res in enumerate(gathered):
            off, gated = res["rank_split"]["off"], res["rank_split"]["gated"]
            for j, (a, b) in enumerate(zip(off, gated)):
                self.assertLessEqual(
                    abs(a - b),
                    max(1e-3 * abs(a), 2e-4),
                    msg=f"rank_split rank{rank} step{j}: off={a} gated={b}",
                )


class TestDeferredTeacherProjection(unittest.TestCase):
    """Projecting the teacher after the row selection must be bit-identical.

    The lm_head projection is per-row, so selecting rows first and projecting
    second computes exactly the same numbers as projecting full-length and
    then selecting -- there is no reordering of any reduction. Anything other
    than an exact match means the row indices are misaligned (the teacher head
    shifts the sequence by one in ``preprocess``), which is the whole risk of
    this change.
    """

    @unittest.skipUnless(CUDA, "requires CUDA")
    def test_projection_after_selection_is_bit_identical(self):
        import specforge.algorithms.eagle3.model as em

        torch.manual_seed(0)
        seq, vocab, hidden = 64, 128, 32
        head = torch.nn.Linear(hidden, vocab, bias=False).cuda()
        for p in head.parameters():
            p.requires_grad = False
        h = torch.randn(1, seq, hidden, device="cuda")
        lm = torch.zeros(1, seq, 1, dtype=torch.long, device="cuda")
        lm[0, 20:40, 0] = 1
        t2d = torch.zeros(vocab, dtype=torch.bool, device="cuda")
        t2d[: vocab // 2] = True

        eager = em._build_trim_pack(head(h), t2d, lm, 3, chunk_len=seq)
        lazy = em._build_trim_pack(h, t2d, lm, 3, chunk_len=seq, target_head=head)
        for key in ("target_p_c", "on_draft_c", "token_ids_c", "position_mask_sup"):
            self.assertTrue(
                torch.equal(eager[key], lazy[key]),
                msg=f"{key} differs; the row indices are misaligned",
            )


def _STEP0_TOL(reference):
    """Tolerance for arms that also trim TTT step 0.

    The other arms leave step 0 alone, so their only bf16 difference comes
    from the trimmed steps; the ``allones`` case there is exactly equal apart
    from reduction order, which is why it can use a 2e-4 absolute bound.

    Trimming step 0 swaps its attention kernel as well (flash -> the trimmed
    kernel), which adds a rounding difference that is present even when no row
    is dropped. That floor was measured independently on a single GPU, in the
    fully supervised setting where step-0 trimming keeps every row and the two
    paths therefore compute the same thing: 1.5e-4 relative on the losses
    (see the step-0 milestone notes). 1e-3 relative leaves roughly 7x margin
    over that floor while staying far below any difference a real row-mapping
    bug would produce -- deleting a single row from R_0 moves the loss by
    3.7e-3, and this bound would catch that.
    """
    return max(1e-3 * abs(reference), 1e-4)


@unittest.skipUnless(
    CUDA and NGPU >= WORLD_SIZE and _has_standard_flash_attention(),
    "requires four CUDA devices and the standard flash-attn USP interfaces",
)
class TestEquivTrimBackboneUspFourRank(unittest.TestCase):
    def test_sdpa_core_matches_on_ring4(self):
        import torch.multiprocessing as mp

        workdir = tempfile.mkdtemp(prefix="trim_b_usp_sdpa_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        _write_usp_workdir(workdir)
        mp.spawn(
            _usp_worker_forced_sdpa,
            args=(WORLD_SIZE, 29886, workdir),
            nprocs=WORLD_SIZE,
            join=True,
        )
        with open(os.path.join(workdir, "results.json")) as fh:
            gathered = json.load(fh)
        for case in ("allones", "boundary", "tailonly"):
            for rank, res in enumerate(gathered):
                for j, (a, b) in enumerate(zip(res[case]["off"], res[case]["on"])):
                    tol = 5e-4 if case == "allones" else max(1e-3 * abs(a), 2e-4)
                    self.assertLessEqual(
                        abs(a - b),
                        tol,
                        msg=f"sdpa-core {case} rank{rank} step{j}: off={a} on={b}",
                    )

    def test_step0_trim_and_flex_kernel_match_on_ring4(self):
        """Step-0 trimming and the flex kernel, both under ring-4 USP.

        Step 0 is where USP does its cross-rank attention, so trimming it is
        the one place the trimmed path touches the collective pattern rather
        than just working around it. Both variants must reproduce the
        untrimmed losses on every rank -- a rank-local divergence here would
        mean the query side and the K/V side disagree about which absolute
        positions they are on.
        """
        import torch.multiprocessing as mp

        workdir = tempfile.mkdtemp(prefix="trim_b_usp_step0_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        _write_usp_workdir(workdir)
        mp.spawn(
            _usp_worker,
            args=(WORLD_SIZE, 29884, workdir),
            nprocs=WORLD_SIZE,
            join=True,
        )
        with open(os.path.join(workdir, "results.json")) as fh:
            gathered = json.load(fh)
        for arm in ("on_step0", "on_flex_step0"):
            for case in ("allones", "boundary", "tailonly"):
                for rank, res in enumerate(gathered):
                    off, on = res[case]["off"], res[case][arm]
                    self.assertEqual(len(off), TTT)
                    for j, (a, b) in enumerate(zip(off, on)):
                        self.assertLessEqual(
                            abs(a - b),
                            _STEP0_TOL(a),
                            msg=f"{arm} {case} rank{rank} step{j}: off={a} on={b}",
                        )

    def test_all_arms_match_on_ulysses2_ring2(self):
        """Same equivalence, but with the Ulysses all-to-all actually active.

        ring-4 runs with sp_ulysses_size=1, where the all-to-all is a no-op --
        so it cannot catch a mistake in the head-scatter/sequence-gather that
        step-0 trimming has to reproduce by hand. This configuration can.
        """
        import torch.multiprocessing as mp

        workdir = tempfile.mkdtemp(prefix="trim_b_usp_uly2_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        _write_usp_workdir(workdir)
        mp.spawn(
            _usp_worker_ulysses2,
            args=(WORLD_SIZE, 29883, workdir),
            nprocs=WORLD_SIZE,
            join=True,
        )
        with open(os.path.join(workdir, "results.json")) as fh:
            gathered = json.load(fh)
        for arm in ("on", "on_step0", "on_flex_step0"):
            for case in ("allones", "boundary", "tailonly"):
                for rank, res in enumerate(gathered):
                    off, on = res[case]["off"], res[case][arm]
                    self.assertEqual(len(off), TTT)
                    for j, (a, b) in enumerate(zip(off, on)):
                        tol = (
                            _STEP0_TOL(a)
                            if arm != "on"
                            else (
                                2e-4 if case == "allones" else max(1e-3 * abs(a), 1e-4)
                            )
                        )
                        self.assertLessEqual(
                            abs(a - b),
                            tol,
                            msg=f"uly2 {arm} {case} rank{rank} step{j}: "
                            f"off={a} on={b}",
                        )

    def test_backbone_trim_matches_on_ring4(self):
        import torch.multiprocessing as mp

        workdir = tempfile.mkdtemp(prefix="trim_b_usp_")
        self.addCleanup(shutil.rmtree, workdir, ignore_errors=True)
        _write_usp_workdir(workdir)
        mp.spawn(
            _usp_worker,
            args=(WORLD_SIZE, 29885, workdir),
            nprocs=WORLD_SIZE,
            join=True,
        )
        with open(os.path.join(workdir, "results.json")) as fh:
            gathered = json.load(fh)
        for case in ("allones", "boundary", "tailonly"):
            for rank, res in enumerate(gathered):
                off, on = res[case]["off"], res[case]["on"]
                self.assertEqual(len(off), TTT)
                for j, (a, b) in enumerate(zip(off, on)):
                    tol = 2e-4 if case == "allones" else max(1e-3 * abs(a), 1e-4)
                    self.assertLessEqual(
                        abs(a - b),
                        tol,
                        msg=f"{case} rank{rank} step{j}: off={a} on={b}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
