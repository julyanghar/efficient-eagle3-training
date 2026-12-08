import copy
import unittest

import torch
import torch.nn.functional as F
from transformers.models.llama.configuration_llama import LlamaConfig

from specforge.modeling.draft.llama3_eagle import LlamaForCausalLMEagle3


class TestStaticTokenQKV(unittest.TestCase):
    def _model(self):
        config = LlamaConfig(
            architectures=["LlamaForCausalLMEagle3"],
            hidden_act="silu",
            hidden_size=8,
            intermediate_size=16,
            max_position_embeddings=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            pad_token_id=0,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            use_cache=True,
            vocab_size=32,
            draft_vocab_size=16,
            pretraining_tp=1,
        )
        return LlamaForCausalLMEagle3(config).to(torch.float64)

    @staticmethod
    def _baseline(model, input_ids, hidden_by_round, rows_by_round):
        outputs = []
        for step, rows in enumerate(rows_by_round):
            aliases = rows + step
            token = model.midlayer.input_layernorm(
                model.embed_input_ids(input_ids.index_select(1, aliases))
            )
            hidden = model.midlayer.hidden_norm(hidden_by_round[step])
            joined = torch.cat((token, hidden), dim=-1)
            outputs.append(model.midlayer.self_attn.q_proj(joined))
            if step > 0:
                outputs.extend(
                    (
                        model.midlayer.self_attn.k_proj(joined),
                        model.midlayer.self_attn.v_proj(joined),
                    )
                )
        full_hidden = model.midlayer.hidden_norm(hidden_by_round[0].new_zeros(1, 12, 8))
        full_token = model.midlayer.input_layernorm(model.embed_input_ids(input_ids))
        full_joined = torch.cat((full_token, full_hidden), dim=-1)
        outputs.extend(
            (
                model.midlayer.self_attn.k_proj(full_joined),
                model.midlayer.self_attn.v_proj(full_joined),
            )
        )
        return outputs

    @staticmethod
    def _hoisted(model, input_ids, hidden_by_round, rows_by_round):
        rows0 = rows_by_round[0]
        static = model.prepare_static_token_qkv(input_ids, rows0)
        master = static["master_positions"]
        inverse = torch.empty(input_ids.shape[1], dtype=torch.long)
        inverse[master] = torch.arange(input_ids.shape[1])
        outputs = []
        hidden_size = model.config.hidden_size
        attn = model.midlayer.self_attn
        for step, rows in enumerate(rows_by_round):
            aliases = rows + step
            hidden = model.midlayer.hidden_norm(hidden_by_round[step])
            q_index = torch.searchsorted(rows0, aliases)
            kv_index = inverse.index_select(0, aliases)
            outputs.append(
                static["q"].index_select(1, q_index)
                + F.linear(hidden, attn.q_proj.weight[:, hidden_size:])
            )
            if step > 0:
                outputs.extend(
                    (
                    static["k"].index_select(1, kv_index)
                    + F.linear(hidden, attn.k_proj.weight[:, hidden_size:]),
                    static["v"].index_select(1, kv_index)
                    + F.linear(hidden, attn.v_proj.weight[:, hidden_size:]),
                    )
                )
        full_hidden = model.midlayer.hidden_norm(hidden_by_round[0].new_zeros(1, 12, 8))
        full_index = inverse.index_select(0, torch.arange(input_ids.shape[1]))
        outputs.extend(
            (
                static["k"].index_select(1, full_index)
                + F.linear(full_hidden, attn.k_proj.weight[:, hidden_size:]),
                static["v"].index_select(1, full_index)
                + F.linear(full_hidden, attn.v_proj.weight[:, hidden_size:]),
            )
        )
        return outputs

    def test_forward_and_gradients_match_full_projection(self):
        torch.manual_seed(7)
        baseline = self._model()
        hoisted = copy.deepcopy(baseline)
        input_ids = torch.arange(12).unsqueeze(0)
        rows_by_round = (
            torch.arange(2, 10),
            torch.arange(2, 9),
            torch.arange(2, 8),
        )
        hidden_values = [
            torch.randn(1, rows.numel(), 8, dtype=torch.float64)
            for rows in rows_by_round
        ]
        baseline_hidden = [value.clone().requires_grad_(True) for value in hidden_values]
        hoisted_hidden = [value.clone().requires_grad_(True) for value in hidden_values]

        expected = self._baseline(
            baseline, input_ids, baseline_hidden, rows_by_round
        )
        actual = self._hoisted(hoisted, input_ids, hoisted_hidden, rows_by_round)
        self.assertEqual(len(expected), len(actual))
        for expected_tensor, actual_tensor in zip(expected, actual):
            torch.testing.assert_close(
                actual_tensor, expected_tensor, rtol=1e-10, atol=1e-12
            )

        expected_loss = sum(
            (index + 1) * tensor.square().mean()
            for index, tensor in enumerate(expected)
        )
        actual_loss = sum(
            (index + 1) * tensor.square().mean()
            for index, tensor in enumerate(actual)
        )
        expected_loss.backward()
        actual_loss.backward()
        for expected_hidden, actual_hidden in zip(baseline_hidden, hoisted_hidden):
            torch.testing.assert_close(
                actual_hidden.grad, expected_hidden.grad, rtol=1e-10, atol=1e-12
            )
        for (expected_name, expected_parameter), (actual_name, actual_parameter) in zip(
            baseline.named_parameters(), hoisted.named_parameters()
        ):
            self.assertEqual(actual_name, expected_name)
            if expected_parameter.grad is None:
                self.assertIsNone(actual_parameter.grad, expected_name)
            else:
                torch.testing.assert_close(
                    actual_parameter.grad,
                    expected_parameter.grad,
                    rtol=1e-5,
                    atol=2e-7,
                    msg=lambda message, name=expected_name: f"{name}: {message}",
                )


if __name__ == "__main__":
    unittest.main()
