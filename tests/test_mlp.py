import unittest

import torch
from torch import nn

from models.transformer import ActionEmbedder, MLP


class MLPTests(unittest.TestCase):
    def test_reference_layouts(self):
        for norm_fn, dropout in (
            (nn.Identity, 0.2),
            (nn.BatchNorm1d, 0.0),
        ):
            with self.subTest(norm=norm_fn):
                model = MLP(4, 8, 4, norm_fn=norm_fn, dropout_p=dropout)
                # FeedForward branch after block-level normalization, or the
                # reference projector MLP with hidden normalization.
                if norm_fn is nn.Identity:
                    reference = nn.Sequential(
                        nn.Linear(4, 8), 
                        nn.GELU(),
                        nn.Dropout(dropout), 
                        nn.Linear(8, 4), 
                        nn.Dropout(dropout),
                    )
                else:
                    reference = nn.Sequential(
                        nn.Linear(4, 8), norm_fn(8), nn.GELU(), nn.Linear(8, 4),
                    )
                for target, source in zip(reference.parameters(), model.parameters()):
                    target.data.copy_(source.data)
                x = torch.randn(6, 4, requires_grad=True)
                reference_x = x.detach().clone().requires_grad_()
                torch.manual_seed(10)
                actual = model(x)
                torch.manual_seed(10)
                expected = reference(reference_x)
                torch.testing.assert_close(actual, expected)
                actual.square().sum().backward()
                expected.square().sum().backward()
                torch.testing.assert_close(x.grad, reference_x.grad)

    def test_embedder_matches_reference_layout(self):
        # upstream Embedder: Conv1d with kernel_size=1, then Linear -> SiLU -> Linear
        embedder = ActionEmbedder(input_dim=3, hidden_dim=5, emb_dim=7, mlp_scale=2)
        conv = nn.Conv1d(3, 5, kernel_size=1)
        mlp = nn.Sequential(nn.Linear(5, 14), nn.SiLU(), nn.Linear(14, 7))
        with torch.no_grad():
            conv.weight.copy_(embedder.input_proj.weight.unsqueeze(-1))
            conv.bias.copy_(embedder.input_proj.bias)
            for target, source in zip(mlp.parameters(), embedder.mlp.parameters()):
                target.copy_(source)
        x = torch.randn(2, 4, 3, requires_grad=True)
        reference_x = x.detach().clone().requires_grad_()
        actual = embedder(x)
        expected = mlp(conv(reference_x.transpose(1, 2)).transpose(1, 2))
        self.assertEqual(actual.shape, (2, 4, 7))
        torch.testing.assert_close(actual, expected)
        actual.square().sum().backward()
        expected.square().sum().backward()
        torch.testing.assert_close(x.grad, reference_x.grad)


if __name__ == "__main__":
    unittest.main()
