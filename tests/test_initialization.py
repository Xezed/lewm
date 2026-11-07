import unittest

import torch
from torch import nn

from models.lewm import LeWM
from models.predictor import Predictor
from models.vit import ViT


class InitializationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.encoder = ViT(image_size=16, patch_size=4, model_dim=24, depth=2)
        self.predictor = Predictor(
            model_dim=24, depth=2, num_heads=3, head_dim=8, mlp_dim=48,
        )
        self.original_parameters = {
            id(parameter): parameter.detach().clone()
            for root in (self.encoder, self.predictor)
            for parameter in root.parameters()
        }
        self.model = LeWM(
            self.encoder, 
            self.predictor,
            action_dim=4, 
            model_dim=24, 
            proj_hidden_dim=48,
        )

    def test_lewm_preserves_component_parameters(self):
        for parameter in self.model.parameters():
            if id(parameter) in self.original_parameters:
                torch.testing.assert_close(
                    parameter, self.original_parameters[id(parameter)], rtol=0, atol=0,
                )

    def test_initialization_matches_upstream(self):
        # Hugging Face ViT init for the encoder 
        # torch.randn for predictor positions
        for module in self.encoder.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                self.assertAlmostEqual(module.weight.std().item(), 0.02, delta=0.005)
                self.assertEqual(torch.count_nonzero(module.bias).item(), 0)
        for token in (self.encoder.cls_token, self.encoder.pos_embed):
            self.assertGreater(token.std().item(), 0.01)
            self.assertLess(token.std().item(), 0.03)
        self.assertGreater(self.predictor.pos_embed.std().item(), 0.7)
        self.assertLess(self.predictor.pos_embed.std().item(), 1.3)


if __name__ == "__main__":
    unittest.main()
