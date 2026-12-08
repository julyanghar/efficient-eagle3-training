# coding=utf-8
"""Static token-side QKV stays reachable through the canonical strategy."""

import unittest

import torch

from specforge.algorithms.builtin import builtin_algorithm_registry
from specforge.runtime.contracts import TrainBatch
from specforge.training.strategies.base import Eagle3TrainStrategy

EAGLE3 = builtin_algorithm_registry().resolve("eagle3")


class _TargetHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(4, 8, bias=False)

    def preprocess(self, input_ids, target, loss_mask):
        return input_ids[:, 1:], target[:, 1:], loss_mask[:, 1:, None]

    def forward(self, hidden):
        return self.fc(hidden)


class _Eagle3(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.kwargs = None

    def forward(self, **kwargs):
        self.kwargs = kwargs
        value = self.weight.sum() + 1.0
        one = [value]
        return one, one, one, one, one, one, one


def _batch():
    return TrainBatch(
        tensors={
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "loss_mask": torch.ones(1, 4, dtype=torch.long),
            "hidden_state": torch.randn(1, 4, 4),
            "target": torch.randn(1, 4, 4),
        },
        sample_ids=["sample-0"],
        strategy="eagle3",
        metadata={"target_repr": "hidden_state"},
    )


class StaticTokenQkvStrategyTest(unittest.TestCase):
    def test_provider_build_forwards_enabled_flag_to_model(self):
        model = _Eagle3()
        strategy = EAGLE3.providers.step.build(
            model,
            target_head=_TargetHead(),
            trim_loss_positions=True,
            trim_backbone_rows=True,
            trim_backbone_rows_max_density=1.0,
            trim_backbone_kernel="flex",
            trim_backbone_step0=True,
            static_token_qkv=True,
            eagle3_empty_cache=False,
        )

        strategy.forward_loss(_batch())

        self.assertTrue(strategy.static_token_qkv)
        self.assertTrue(model.kwargs["static_token_qkv"])
        self.assertFalse(strategy.eagle3_empty_cache)
        self.assertFalse(model.kwargs["eagle3_empty_cache"])

    def test_default_flag_stays_disabled(self):
        model = _Eagle3()
        strategy = Eagle3TrainStrategy(model, target_head=_TargetHead())

        strategy.forward_loss(_batch())

        self.assertFalse(strategy.static_token_qkv)
        self.assertFalse(model.kwargs["static_token_qkv"])
        self.assertTrue(strategy.eagle3_empty_cache)
        self.assertTrue(model.kwargs["eagle3_empty_cache"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
