import math

import torch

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
        self.norm1 = nn.LayerNorm(model_dim, eps=1e-6)
        self.norm2 = nn.LayerNorm(model_dim, eps=1e-6)
        self.mhsa = MultiheadSelfAttention(model_dim, heads_num, dropout_p, is_causal)
        self.mlp = MLP(model_dim, mlp_dim, model_dim, dropout_p=dropout_p)

    def forward(self, x):
        x = x + self.mhsa(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerAdaLNZeroBlock(TransformerBlock):
    def __init__(self, model_dim, heads_num, mlp_dim, dropout_p, is_causal):
        super().__init__(model_dim, heads_num, mlp_dim, dropout_p, is_causal)
        self.norm1 = nn.LayerNorm(model_dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(model_dim, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_dim, 6 * model_dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, c):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(c).chunk(6, dim=-1)
        )
        attn_input = self.norm1(x) * (1 + scale_attn) + shift_attn
        x = x + gate_attn * self.mhsa(attn_input)
        mlp_input = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        return x + gate_mlp * self.mlp(mlp_input)


class MLP(nn.Module):
    def __init__(
            self, 
            input_dim, 
            hidden_dim, 
            output_dim, 
            activation_fn=nn.GELU, 
            dropout_p=0.0,
        ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            activation_fn(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, output_dim),
            nn.Dropout(dropout_p),
        )

    def forward(self, x):
        return self.mlp(x)


class MultiheadSelfAttention(nn.Module):
    def __init__(self, model_dim, heads_num, dropout_p, is_causal):
        super().__init__()
        if heads_num <= 0 or model_dim % heads_num != 0:
            raise ValueError("model_dim must be divisible by a positive heads_num")

        self.model_dim = model_dim
        self.heads_num = heads_num
        self.dropout_p = dropout_p
        self.is_causal = is_causal

        self.qkv_proj = nn.Linear(model_dim, model_dim * 3, bias=False)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.out_dropout = nn.Dropout(dropout_p)

    def forward(
            self, x: torch.Tensor,
        ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        qkv = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = (
            t.reshape(batch_size, seq_len, self.heads_num, -1).transpose(1, 2)
            for t in qkv
        )
        
        dropout_p = self.dropout_p if self.training else 0.0
        x = scaled_dot_product_attention(
            q, k, v, dropout_p=dropout_p, is_causal=self.is_causal,
        )
        x = x.transpose(1, 2).reshape(batch_size, seq_len, self.model_dim)

        return self.out_dropout(self.out_proj(x))
