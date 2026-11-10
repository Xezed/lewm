import unittest

import torch

from losses import SIGReg


def reference_sigreg(embeddings, knots, num_proj):
    """Reference formula, with its original (T, B, D) layout."""
    t = torch.linspace(0, 3, knots)
    dt = 3 / (knots - 1)
    weights = torch.full((knots,), 2 * dt)
    weights[[0, -1]] = dt
    phi = torch.exp(-t.square() / 2)
    weights = weights * phi
    directions = torch.randn(embeddings.size(-1), num_proj)
    directions = directions / directions.norm(p=2, dim=0)
    phases = (embeddings @ directions).unsqueeze(-1) * t
    error = (phases.cos().mean(-3) - phi).square() + phases.sin().mean(-3).square()
    return ((error @ weights) * embeddings.size(-2)).mean()


class SIGRegTests(unittest.TestCase):
    def test_matches_reference_value_and_gradient(self):
        torch.manual_seed(5)
        embeddings = torch.randn(7, 3, 8, requires_grad=True)
        reference_input = embeddings.detach().transpose(0, 1).requires_grad_()
        loss_fn = SIGReg(knots=9, num_proj=32)
        torch.manual_seed(10)
        actual = loss_fn(embeddings)
        torch.manual_seed(10)
        expected = reference_sigreg(reference_input, knots=9, num_proj=32)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        expected.backward()
        torch.testing.assert_close(embeddings.grad, reference_input.grad.transpose(0, 1))

    def test_collapsed_embeddings_match_analytic_loss(self):
        loss_fn = SIGReg(num_proj=16)
        actual = loss_fn(torch.zeros(7, 3, 8))
        expected = 7 * ((1 - loss_fn.gaussian_cf).square() * loss_fn.integration_coefficients).sum()
        torch.testing.assert_close(actual, expected)

    def test_batch_scaling_separates_gaussian_from_partial_collapse(self):
        # Scaling by N makes SIGReg a test statistic: it stays O(1) for N(0, I) samples
        # at any batch size, but grows linearly in N for anything else.
        torch.manual_seed(7)
        loss_fn = SIGReg(num_proj=256)
        gaussian = [loss_fn(torch.randn(n, 1, 16)).item() for n in (256, 4096)]
        half_collapsed = [
            loss_fn(torch.cat((torch.randn(n, 1, 8), torch.zeros(n, 1, 8)), dim=-1)).item()
            for n in (256, 4096)
        ]
        self.assertLess(gaussian[1], 2 * gaussian[0])
        self.assertGreater(half_collapsed[1], 8 * half_collapsed[0])

    def test_autocast_preserves_float32_calculation(self):
        embeddings = torch.randn(7, 3, 8, dtype=torch.bfloat16, requires_grad=True)
        loss_fn = SIGReg(num_proj=16)
        torch.manual_seed(10)
        expected = loss_fn(embeddings.float())
        torch.manual_seed(10)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = loss_fn(embeddings)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.backward()
        self.assertTrue(torch.isfinite(embeddings.grad).all())

    def test_constants_are_buffers(self):
        loss_fn = SIGReg()
        self.assertEqual(list(loss_fn.parameters()), [])
        self.assertEqual(set(loss_fn.state_dict()), {"frequencies", "gaussian_cf", "integration_coefficients"})


if __name__ == "__main__":
    unittest.main()
