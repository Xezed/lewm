import unittest

import torch
from torch import nn

from models.transformer import MultiheadSelfAttention, TransformerAdaLNZeroBlock


class TransformerBlockTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.randn(2, 4, 8)
        self.c = torch.randn_like(self.x)

    def test_attention_matches_torch_multihead_attention(self):
        for is_causal in (False, True):
            with self.subTest(is_causal=is_causal):
                attention = MultiheadSelfAttention(8, 2, is_causal=is_causal, qkv_bias=True)
                reference = nn.MultiheadAttention(8, 2, batch_first=True)
                with torch.no_grad():
                    reference.in_proj_weight.copy_(attention.qkv_proj.weight)
                    reference.in_proj_bias.copy_(attention.qkv_proj.bias)
                    reference.out_proj.weight.copy_(attention.out_proj.weight)
                    reference.out_proj.bias.copy_(attention.out_proj.bias)
                future = torch.ones(4, 4, dtype=torch.bool).triu(1) if is_causal else None
                expected, _ = reference(self.x, self.x, self.x, attn_mask=future, need_weights=False)
                torch.testing.assert_close(attention(self.x), expected)

    def test_modulation_reaches_qkv_and_mlp_without_renormalization(self):
        block = TransformerAdaLNZeroBlock(8, 2, 16, 0.0, True)
        with torch.no_grad():
            block.modulation[-1].weight.zero_()
            block.modulation[-1].bias.zero_()
            # A uniform shift would be erased by LayerNorm after modulation.
            block.modulation[-1].bias[:8].fill_(2)
            block.modulation[-1].bias[8:16].fill_(0.5)
            block.modulation[-1].bias[24:32].fill_(3)
        observed = {}

        def capture(name):
            def hook(module, args):
                observed[name] = args[0].detach().clone()
            return hook

        block.attention.qkv_proj.register_forward_pre_hook(capture("attention"))
        block.mlp.register_forward_pre_hook(capture("mlp"))
        block(self.x, self.c)
        torch.testing.assert_close(observed["attention"], block.norm1(self.x) * 1.5 + 2)
        torch.testing.assert_close(observed["mlp"], block.norm2(self.x) + 3)


if __name__ == "__main__":
    unittest.main()
