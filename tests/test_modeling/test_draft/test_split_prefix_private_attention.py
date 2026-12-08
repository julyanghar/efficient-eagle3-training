"""Independent explicit reference for the isolated split-attention experiment."""

import math
import unittest

import torch


def reference_attention(q, k0, v0, positions, *private):
    """Enumerate each query's original-position prefix and same-chain private keys."""
    depth = len(private) // 2
    keys, values = private[:depth], private[depth:]
    rows = []
    for row, pos in enumerate(positions.reshape(-1).tolist()):
        prefix_end = min(max(pos + 1, 0), k0.shape[2])
        kk = torch.cat(
            [k0[:, :, :prefix_end]] + [k[:, :, row : row + 1] for k in keys], dim=2
        )
        vv = torch.cat(
            [v0[:, :, :prefix_end]] + [v[:, :, row : row + 1] for v in values], dim=2
        )
        score = torch.einsum("bhgd,bhkd->bhgk", q[:, :, :, row], kk) / math.sqrt(
            q.shape[-1]
        )
        rows.append(torch.einsum("bhgk,bhkd->bhgd", score.softmax(-1), vv))
    return torch.stack(rows, dim=3)


class TestSplitAlgebra(unittest.TestCase):
    def test_merge_and_gradcheck(self):
        torch.manual_seed(57)
        q = torch.randn(3, dtype=torch.float64, requires_grad=True)
        ka = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        kb = torch.randn(1, 3, dtype=torch.float64, requires_grad=True)
        va = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
        vb = torch.randn(1, 2, dtype=torch.float64, requires_grad=True)

        def merge(q, ka, kb, va, vb):
            sa = ka @ q / math.sqrt(3)
            sb = kb @ q / math.sqrt(3)
            la = sa.logsumexp(0)
            lb = sb.logsumexp(0)
            l = torch.logaddexp(la, lb)
            return (la - l).exp() * (sa.softmax(0) @ va) + (lb - l).exp() * (
                sb.softmax(0) @ vb
            )

        inputs = (q, ka, kb, va, vb)
        expected = (torch.cat([ka, kb]) @ q / math.sqrt(3)).softmax(0) @ torch.cat(
            [va, vb]
        )
        torch.testing.assert_close(merge(*inputs), expected, atol=1e-10, rtol=1e-8)
        self.assertTrue(torch.autograd.gradcheck(merge, inputs))


if __name__ == "__main__":
    unittest.main()
