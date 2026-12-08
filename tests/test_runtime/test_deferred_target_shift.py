# coding=utf-8
"""Deferred offline target shifting preserves the historical teacher rows."""

import os
import types
import unittest
from unittest import mock

import torch

from specforge.algorithms.eagle3.model import _build_trim_pack
from specforge.modeling.target.target_head import TargetHead
from specforge.runtime.contracts import TrainBatch
from specforge.training.strategies.base import (
    EAGLE3_DEFER_TARGET_SHIFT_ENV,
    Eagle3TrainStrategy,
)


def _independent_right_shift(tensor: torch.Tensor) -> torch.Tensor:
    result = torch.empty_like(tensor)
    if tensor.shape[1] > 1:
        result[:, :-1].copy_(tensor[:, 1:])
    result[:, -1:].zero_()
    return result


class _RecordingTargetHead(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 8, bias=False)
        self.shift_target_calls = []
        self.selected_hidden = []

    def preprocess(self, input_ids, target, loss_mask, *, shift_target=True):
        self.shift_target_calls.append(bool(shift_target))
        if shift_target:
            target = _independent_right_shift(target)
        input_ids = _independent_right_shift(input_ids)
        return input_ids, target, loss_mask[..., None]

    def forward(self, hidden):
        self.selected_hidden.append(hidden.detach().clone())
        return self.fc(hidden)


class _CapturingEagle3(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.kwargs = None

    def forward(self, **kwargs):
        self.kwargs = kwargs
        value = self.weight.sum() + 1.0
        values = [value]
        return values, values, values, values, values, values, values


class _CompactDraft(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        selected = torch.tensor([0, 3, 7])
        t2d = torch.zeros(8, dtype=torch.bool)
        t2d[selected] = True
        self.config = types.SimpleNamespace(draft_vocab_size=3)
        self.register_buffer("t2d", t2d)
        self.register_buffer("d2t", selected - torch.arange(3))


class _CompactEagle3(_CapturingEagle3):
    def __init__(self) -> None:
        super().__init__()
        self.draft_model = _CompactDraft()


def _batch(*, loss_mask=None, batch_size=1, target_repr="hidden_state"):
    length = 5
    if loss_mask is None:
        loss_mask = torch.tensor([[0, 1, 0, 1, 0]], dtype=torch.long)
    loss_mask = loss_mask.expand(batch_size, -1).clone()
    target_width = 4 if target_repr == "hidden_state" else 8
    target = torch.arange(
        batch_size * length * target_width, dtype=torch.float32
    ).reshape(batch_size, length, target_width)
    return TrainBatch(
        tensors={
            "input_ids": torch.arange(batch_size * length).reshape(batch_size, length),
            "attention_mask": torch.ones(batch_size, length, dtype=torch.long),
            "loss_mask": loss_mask,
            "hidden_state": torch.randn(batch_size, length, 4),
            "target": target,
        },
        sample_ids=[f"sample-{index}" for index in range(batch_size)],
        strategy="eagle3",
        metadata={"target_repr": target_repr},
    )


def _strategy_forward(flag, batch):
    model = _CapturingEagle3()
    head = _RecordingTargetHead()
    environment = {}
    if flag is not None:
        environment[EAGLE3_DEFER_TARGET_SHIFT_ENV] = flag
    with mock.patch.dict(os.environ, environment, clear=False):
        if flag is None:
            os.environ.pop(EAGLE3_DEFER_TARGET_SHIFT_ENV, None)
        strategy = Eagle3TrainStrategy(
            model,
            target_head=head,
            trim_loss_positions=True,
        )
        original_target = batch.tensors["target"]
        original_input_ids = batch.tensors["input_ids"]
        strategy.forward_loss(batch)
    return strategy, model, head, original_target, original_input_ids


def _assert_nested_exact(test_case, actual, expected):
    if isinstance(actual, torch.Tensor):
        test_case.assertTrue(torch.equal(actual, expected))
    elif isinstance(actual, dict):
        test_case.assertEqual(actual.keys(), expected.keys())
        for key in actual:
            _assert_nested_exact(test_case, actual[key], expected[key])
    elif isinstance(actual, (list, tuple)):
        test_case.assertIsInstance(expected, type(actual))
        test_case.assertEqual(len(actual), len(expected))
        for left_item, right_item in zip(actual, expected):
            _assert_nested_exact(test_case, left_item, right_item)
    else:
        test_case.assertEqual(actual, expected)


class DeferredTargetShiftTest(unittest.TestCase):
    def test_target_head_skip_preserves_target_storage_only(self):
        input_ids = torch.tensor([[1, 2, 3, 4]])
        target = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
        loss_mask = torch.tensor([[0, 1, 1, 0]])

        shifted_ids, shifted_target, shifted_mask = TargetHead.preprocess(
            object(), input_ids, target, loss_mask
        )
        deferred_ids, deferred_target, deferred_mask = TargetHead.preprocess(
            object(), input_ids, target, loss_mask, shift_target=False
        )

        self.assertTrue(torch.equal(shifted_target, _independent_right_shift(target)))
        self.assertNotEqual(shifted_target.data_ptr(), target.data_ptr())
        self.assertEqual(deferred_target.data_ptr(), target.data_ptr())
        self.assertTrue(torch.equal(shifted_ids, deferred_ids))
        self.assertTrue(torch.equal(shifted_mask, deferred_mask))

    def test_trim_pack_matches_independent_oracle_and_detects_wrong_offset(self):
        raw_target = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
        shifted_target = _independent_right_shift(raw_target)
        t2d = torch.zeros(8, dtype=torch.bool)
        t2d[[0, 3, 7]] = True
        head = _RecordingTargetHead()
        with torch.no_grad():
            head.fc.weight.copy_(torch.arange(32).reshape(8, 4) / 17)

        for supervised_positions in ((0, 2, 4), (1, 2, 3)):
            with self.subTest(supervised_positions=supervised_positions):
                loss_mask = torch.zeros(1, 6, 1, dtype=torch.long)
                loss_mask[:, supervised_positions] = 1
                expected = _build_trim_pack(
                    shifted_target,
                    t2d,
                    loss_mask,
                    length=3,
                    chunk_len=6,
                    backbone_rows=True,
                    target_head=head,
                    supervised_positions=supervised_positions,
                )
                expected_hidden = head.selected_hidden[-1]
                actual = _build_trim_pack(
                    raw_target,
                    t2d,
                    loss_mask,
                    length=3,
                    chunk_len=6,
                    backbone_rows=True,
                    target_head=head,
                    supervised_positions=supervised_positions,
                    target_unshifted=True,
                )
                actual_hidden = head.selected_hidden[-1]

                independent = raw_target[
                    :, [position + 1 for position in supervised_positions]
                ]
                self.assertTrue(torch.equal(expected_hidden, independent))
                self.assertTrue(torch.equal(actual_hidden, independent))
                _assert_nested_exact(self, actual, expected)

                _build_trim_pack(
                    raw_target,
                    t2d,
                    loss_mask,
                    length=3,
                    chunk_len=6,
                    backbone_rows=True,
                    target_head=head,
                    supervised_positions=supervised_positions,
                )
                wrong_offset_hidden = head.selected_hidden[-1]
                self.assertFalse(torch.equal(wrong_offset_hidden, independent))

    def test_enabled_strategy_defers_only_target_shift(self):
        batch = _batch()
        strategy, model, head, original_target, original_ids = _strategy_forward(
            "1", batch
        )

        self.assertTrue(strategy.defer_target_shift)
        self.assertEqual(head.shift_target_calls, [False])
        self.assertTrue(model.kwargs["deferred_target_unshifted"])
        self.assertEqual(model.kwargs["target"].data_ptr(), original_target.data_ptr())
        self.assertEqual(model.kwargs["target"].shape, original_target.shape)
        self.assertEqual(model.kwargs["target"].dtype, original_target.dtype)
        self.assertTrue(
            torch.equal(
                model.kwargs["input_ids"], _independent_right_shift(original_ids)
            )
        )

    def test_default_and_explicit_zero_preserve_legacy_path(self):
        for flag in (None, "0"):
            with self.subTest(flag=flag):
                batch = _batch()
                strategy, model, head, original_target, _ = _strategy_forward(
                    flag, batch
                )
                self.assertFalse(strategy.defer_target_shift)
                self.assertEqual(head.shift_target_calls, [True])
                self.assertFalse(model.kwargs["deferred_target_unshifted"])
                self.assertNotEqual(
                    model.kwargs["target"].data_ptr(), original_target.data_ptr()
                )
                self.assertTrue(
                    torch.equal(
                        model.kwargs["target"],
                        _independent_right_shift(original_target),
                    )
                )

    def test_terminal_all_supervised_zero_and_length_one_fall_back(self):
        masks = (
            torch.tensor([[0, 0, 0, 0, 1]]),
            torch.ones(1, 5, dtype=torch.long),
            torch.zeros(1, 5, dtype=torch.long),
        )
        for mask in masks:
            with self.subTest(mask=mask.tolist()):
                batch = _batch(loss_mask=mask)
                _, model, head, original_target, _ = _strategy_forward("1", batch)
                self.assertEqual(head.shift_target_calls, [False, True])
                self.assertFalse(model.kwargs["deferred_target_unshifted"])
                self.assertTrue(
                    torch.equal(
                        model.kwargs["target"],
                        _independent_right_shift(original_target),
                    )
                )

        batch = _batch(loss_mask=torch.ones(1, 5, dtype=torch.long))
        for name, value in tuple(batch.tensors.items()):
            if isinstance(value, torch.Tensor) and value.ndim >= 2:
                batch.tensors[name] = value[:, :1]
        _, model, head, _, _ = _strategy_forward("1", batch)
        self.assertEqual(head.shift_target_calls, [False, True])
        self.assertFalse(model.kwargs["deferred_target_unshifted"])

    def test_nonhidden_and_batch_two_do_not_use_deferred_contract(self):
        for batch in (_batch(target_repr="logits"), _batch(batch_size=2)):
            with self.subTest(target_repr=batch.metadata["target_repr"]):
                _, model, head, _, _ = _strategy_forward("1", batch)
                self.assertNotIn("deferred_target_unshifted", model.kwargs)
                if batch.metadata["target_repr"] == "hidden_state":
                    self.assertEqual(head.shift_target_calls, [True])
                else:
                    self.assertEqual(head.shift_target_calls, [])

    def test_compact_teacher_keeps_legacy_preprocess_contract(self):
        model = _CompactEagle3()
        head = _RecordingTargetHead()
        with mock.patch.dict(
            os.environ, {EAGLE3_DEFER_TARGET_SHIFT_ENV: "1"}, clear=False
        ):
            strategy = Eagle3TrainStrategy(
                model,
                target_head=head,
                trim_loss_positions=True,
                compact_teacher=True,
                compact_teacher_chunk_size=2,
            )
            strategy.forward_loss(_batch())
        self.assertTrue(strategy.defer_target_shift)
        self.assertEqual(head.shift_target_calls, [True])
        self.assertNotIn("deferred_target_unshifted", model.kwargs)
        self.assertIsNone(model.kwargs["target"])

    def test_invalid_environment_value_fails_fast(self):
        with mock.patch.dict(
            os.environ, {EAGLE3_DEFER_TARGET_SHIFT_ENV: "yes"}, clear=False
        ):
            with self.assertRaisesRegex(ValueError, EAGLE3_DEFER_TARGET_SHIFT_ENV):
                Eagle3TrainStrategy(_CapturingEagle3())

    def test_model_contract_rejects_missing_prerequisites(self):
        from specforge.algorithms.eagle3.model import OnlineEagle3Model

        # Validate the explicit precondition without constructing the full
        # model by binding a minimal object and stopping at the early guard.
        model = object.__new__(OnlineEagle3Model)
        common = {
            "input_ids": torch.zeros(1, 2, dtype=torch.long),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "target": torch.zeros(1, 2, 4),
            "loss_mask": torch.ones(1, 2, 1),
            "hidden_states": torch.zeros(1, 2, 4),
            "deferred_target_unshifted": True,
        }
        with self.assertRaisesRegex(ValueError, "requires deferred_target_head"):
            OnlineEagle3Model.forward(model, **common)


if __name__ == "__main__":
    unittest.main(verbosity=2)
