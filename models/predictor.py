import torch
from torch import nn

from .transformer import TransformerAdaLNZeroBlock


class Predictor(nn.Module):
    def __init__(
        self,
        num_frames=3,
        model_dim=192,
        depth=6,
        num_heads=16,
        head_dim=64,
        mlp_dim=2048,
        dropout_p=0.1,
        post_modulation_norm=False,
    ):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, num_frames, model_dim))
        self.blocks = nn.ModuleList([
            TransformerAdaLNZeroBlock(
                model_dim, 
                num_heads, 
                mlp_dim, 
                dropout_p,
                is_causal=True, 
                head_dim=head_dim,
                post_modulation_norm=post_modulation_norm,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, x, actions):
        x = x + self.pos_embed[:, :x.shape[1]]
        for block in self.blocks:
            x = block(x, actions)
        return self.norm(x)
