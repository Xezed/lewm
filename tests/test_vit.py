import unittest

import torch

from models.vit import ViT


class ViTTests(unittest.TestCase):
    def test_tokens_and_cls_output(self):
        model = ViT(image_size=16, patch_size=4, model_dim=24, depth=2, num_heads=3).eval()
        x = torch.randn(2, 3, 16, 16)
        captured = []
        handle = model.blocks.register_forward_hook(
            lambda module, inputs, output: captured.append(output)
        )
        embedding = model(x)
        handle.remove()
        tokens = captured[0]
        self.assertEqual(tokens.shape, (2, 17, 24))
        torch.testing.assert_close(embedding, model.norm(tokens)[:, 0])

    def test_cls_receives_image_information_and_gradients(self):
        torch.manual_seed(10)
        model = ViT(image_size=16, patch_size=4, model_dim=24, depth=2, num_heads=3)
        x = torch.randn(2, 3, 16, 16, requires_grad=True)
        output = model(x)
        self.assertFalse(torch.allclose(output, model(torch.zeros_like(x))))
        output[:, 0].sum().backward()
        # With causal attention, the first (CLS) token cannot see any patches.
        self.assertGreater(x.grad[:, :, -4:, -4:].abs().sum().item(), 0)
        for parameter in (model.cls_token, model.pos_embed, model.patch_embed.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
