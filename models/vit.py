import torch

from einops import rearrange
from torch import nn

from .transformer import TransformerBlock, init_linear_weights


class ViT(nn.Module):
    def __init__(
        self,
        image_size=224,
        patch_size=14,
        in_channels=3,
        model_dim=192,
        depth=12,
        heads_num=3,
        mlp_ratio=4,
    ):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        self.model_dim = model_dim
        self.patch_embed = nn.Conv2d(
            in_channels, model_dim, kernel_size=patch_size, stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, model_dim))
        num_patches = (image_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, model_dim))
        self.blocks = nn.Sequential(*[
            TransformerBlock(
                model_dim,
                heads_num,
                mlp_dim=int(model_dim * mlp_ratio),
                is_causal=False, 
                qkv_bias=True,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(model_dim)
        self.apply(init_linear_weights)
        patch_std = (in_channels * patch_size ** 2 + model_dim) ** -0.5
        nn.init.trunc_normal_(
            self.patch_embed.weight,
            std=patch_std, a=-3 * patch_std, b=3 * patch_std,
        )
        nn.init.zeros_(self.patch_embed.bias)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x):
        x = self.patch_embed(x)
        x = rearrange(x, "b d h w -> b (h w) d")
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        return self.norm(self.blocks(x))[:, 0]
