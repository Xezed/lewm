import torch
from torch import nn

from .transformer import TransformerAdaLNZeroBlock, init_linear_weights


class Predictor(nn.Module):
    def __init__(
        self,
        num_frames=3,
        model_dim=192,
        depth=6,
        heads_num=16,
        head_dim=64,
        mlp_dim=2048,
        dropout_p=0.1,
    ):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, num_frames, model_dim))
        self.blocks = nn.ModuleList([
            TransformerAdaLNZeroBlock(
                model_dim, heads_num, mlp_dim, dropout_p,
                is_causal=True, head_dim=head_dim,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(model_dim)
        self.apply(init_linear_weights)

        # Restore zeros in AdaLNZeroBlock after .apply().
        for block in self.blocks:
            nn.init.zeros_(block.modulation[-1].weight)
            nn.init.zeros_(block.modulation[-1].bias)

    def forward(self, x, actions):
        x = x + self.pos_embed[:, :x.shape[1]]
        for block in self.blocks:
            x = block(x, actions)
        return self.norm(x)
