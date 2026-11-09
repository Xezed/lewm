import unittest

import torch
from torch import nn

from models.predictor import Predictor


class PredictorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = Predictor(
            num_frames=4, 
            model_dim=12, 
            depth=2, 
            num_heads=2,
            head_dim=8, 
            mlp_dim=24, 
            dropout_p=0.1,
        )
        self.x = torch.randn(2, 4, 12)
        self.actions = torch.randn_like(self.x)

    def activate_gates(self):
        for block in self.model.blocks:
            nn.init.normal_(block.modulation[-1].weight, std=0.1)

    def test_initial_output_and_gate_gradients(self):
        output = self.model(self.x, self.actions)
        torch.testing.assert_close(output, self.model.norm(self.x + self.model.pos_embed))
        (output * torch.randn_like(output)).sum().backward()
        for block in self.model.blocks:
            self.assertEqual(torch.count_nonzero(block.modulation[-1].weight).item(), 0)
            gate_grad = block.modulation[-1].weight.grad.chunk(6)[2]
            self.assertGreater(gate_grad.abs().sum().item(), 0)

    def test_causality_and_shorter_context(self):
        self.activate_gates()
        self.model.eval()
        original = self.model(self.x, self.actions)
        x, actions = self.x.clone(), self.actions.clone()
        x[:, 2:] = torch.randn_like(x[:, 2:]) * 10
        actions[:, 2:] = torch.randn_like(actions[:, 2:]) * 10
        torch.testing.assert_close(original[:, :2], self.model(x, actions)[:, :2])
        torch.testing.assert_close(original[:, :2], self.model(self.x[:, :2], self.actions[:, :2]))

    def test_conditioning_and_dropout(self):
        self.activate_gates()
        self.model.eval()
        actions = self.actions.clone().requires_grad_()
        output = self.model(self.x, actions)
        self.assertFalse(torch.allclose(output, self.model(self.x, torch.zeros_like(actions))))
        (output * torch.randn_like(output)).sum().backward()
        self.assertGreater(actions.grad.abs().sum().item(), 0)
        torch.testing.assert_close(output, self.model(self.x, actions), rtol=0, atol=0)
        self.model.train()
        self.assertFalse(torch.allclose(
            self.model(self.x, actions), self.model(self.x, actions),
        ))


if __name__ == "__main__":
    unittest.main()
