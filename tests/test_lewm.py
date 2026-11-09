import unittest

import torch
from torch import nn

from losses import SIGReg
from models.lewm import LeWM
from models.predictor import Predictor
from models.vit import ViT


class LeWMTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.encoder = ViT(image_size=8, patch_size=4, model_dim=12, depth=1)
        self.predictor = Predictor(
            num_frames=3, 
            model_dim=12, 
            depth=1, 
            num_heads=2,
            head_dim=8, 
            mlp_dim=24, 
            dropout_p=0,
        )
        self.model = LeWM(
            self.encoder, 
            self.predictor, 
            action_dim=4,
            model_dim=12, 
            proj_hidden_dim=24,
        )
        self.images = torch.randn(2, 4, 3, 8, 8)
        self.actions = torch.randn(2, 4, 4)

    def test_output_shapes_and_projector_batching(self):
        output = self.model(self.images, self.actions)
        self.assertEqual(output["emb"].shape, (2, 4, 12))
        self.assertEqual(output["pred"].shape, (2, 3, 12))
        self.assertEqual(self.model.emb_projector.mlp[1].num_batches_tracked.item(), 1)
        self.assertEqual(self.model.pred_projector.mlp[1].num_batches_tracked.item(), 1)

    def test_backward_reaches_every_parameter(self):
        for block in self.predictor.blocks:
            nn.init.normal_(block.modulation[-1].weight, std=0.1)
        output = self.model(self.images, self.actions)
        loss = (output["pred"] - output["emb"][:, 1:]).square().mean()
        loss = loss + 0.09 * SIGReg(num_proj=32)(output["emb"])
        loss.backward()
        for name, parameter in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_each_prediction_uses_actions_up_to_its_frame(self):
        # open gates so actions have an effect
        for block in self.predictor.blocks:
            nn.init.normal_(block.modulation[-1].weight, std=0.1)
        # stops BatchNorm from mixing frames
        self.model.eval()
        pred = self.model(self.images, self.actions)["pred"]
        for t in range(4):
            actions = self.actions.clone()
            actions[:, t] += 1
            changed_pred = self.model(self.images, actions)["pred"]
            # before :t
            torch.testing.assert_close(changed_pred[:, :t], pred[:, :t], rtol=0, atol=0)
            if t < 3:
                # at t
                self.assertFalse(torch.allclose(changed_pred[:, t], pred[:, t]))

    def test_eval_outputs_do_not_depend_on_the_rest_of_the_batch(self):
        self.model.eval()
        output = self.model(self.images, self.actions)
        alone = self.model(self.images[:1], self.actions[:1])
        torch.testing.assert_close(alone["emb"], output["emb"][:1])
        torch.testing.assert_close(alone["pred"], output["pred"][:1])

    def test_larger_prediction_offset(self):
        self.model.num_preds = 2
        output = self.model(self.images, self.actions)
        self.assertEqual(output["pred"].shape, (2, 2, 12))
        self.assertEqual(output["emb"][:, 2:].shape, output["pred"].shape)


if __name__ == "__main__":
    unittest.main()
