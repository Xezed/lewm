import math

import torch

from einops import rearrange
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


# self.apply(init_weights)
def init_weights(module):
    if isinstance(module, nn.Linear):
        in_features, out_features = module.weight.shape
        std = math.sqrt(1/(in_features+out_features))
        nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-3*std, b=3*std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class TransformerBlock(nn.Module):
    def __init__(self, model_dim, heads_num, mlp_dim, dropout_p, is_causal):
        super().__init__()
        self.mhsa = MultiheadSelfAttention(model_dim, heads_num, dropout_p, is_causal)
        self.mlp = MLP(model_dim, mlp_dim, model_dim)

    def forward(self, x):
        x = self.mhsa.forward(x) + x
        x = self.mlp.forward(x) + x
        return x


class MLP(nn.Module):
    def __init__(
            self, 
            input_dim, 
            hidden_dim, 
            output_dim, 
            activation_fn=nn.GELU, 
            norm_fn=nn.LayerNorm
        ):
        super().__init__()
        self.mlp = nn.Sequential(
            norm_fn(input_dim),
            nn.Linear(input_dim, hidden_dim),
            activation_fn(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.mlp(x)


class MultiheadSelfAttention(nn.Module):
    def __init__(self, model_dim, heads_num, dropout_p, is_causal):
        super().__init__()

        self.model_dim = model_dim
        self.heads_num = heads_num
        self.dropout_p = dropout_p
        self.is_causal = is_causal

        self.norm = nn.LayerNorm(model_dim)
        self.qkv_proj = nn.Linear(model_dim, model_dim * 3, bias=False)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(
            self, x: torch.Tensor,
        ) -> torch.Tensor:
        x = self.norm(x)

        qkv = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(t, "... t (h d) -> ... h t d", h=self.heads)
            for t in qkv
        )
        
        dropout_p = self.dropout_p if self.training else 0.0
        x = rearrange(
            scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=self.is_causal), 
            '... h t d -> ... t (h d)',
        )

        return self.out_proj(x)