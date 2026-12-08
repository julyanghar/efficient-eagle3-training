# coding=utf-8
"""The EAGLE3 product switch gates the real CUDA cache-release site."""

import unittest
from unittest import mock

import torch

from specforge.algorithms.eagle3.model import OnlineEagle3Model


class _StopAfterEmptyCache(RuntimeError):
    pass


class _Draft(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.t2d = torch.tensor([0], dtype=torch.long)

    def project_hidden_states(self, _hidden_states):
        raise _StopAfterEmptyCache


class Eagle3EmptyCacheTest(unittest.TestCase):
    def _run_to_post_cache_sentinel(self, **forward_options):
        model = OnlineEagle3Model(_Draft(), length=1, attention_backend="sdpa")
        target_tables = (
            torch.zeros(1, 1, 1),
            torch.zeros(1, 1, 1),
            torch.zeros(1, 1, dtype=torch.long),
            torch.ones(1, 1, 1),
        )
        with (
            mock.patch(
                "specforge.algorithms.eagle3.model._compute_target_p_padded",
                return_value=target_tables,
            ),
            mock.patch.object(torch.cuda, "empty_cache") as empty_cache,
            self.assertRaises(_StopAfterEmptyCache),
        ):
            model(
                input_ids=torch.ones(1, 1, dtype=torch.long),
                attention_mask=torch.ones(1, 1, dtype=torch.long),
                target=torch.zeros(1, 1, 1),
                loss_mask=torch.ones(1, 1),
                hidden_states=torch.zeros(1, 1, 1),
                **forward_options,
            )
        return empty_cache.call_count

    def test_default_preserves_one_empty_cache_call(self):
        self.assertEqual(self._run_to_post_cache_sentinel(), 1)

    def test_enabled_calls_empty_cache_once(self):
        self.assertEqual(self._run_to_post_cache_sentinel(eagle3_empty_cache=True), 1)

    def test_disabled_skips_empty_cache(self):
        self.assertEqual(self._run_to_post_cache_sentinel(eagle3_empty_cache=False), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
