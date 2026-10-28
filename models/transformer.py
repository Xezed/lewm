import torch

from einops import rearrange
from torch import nn
from torch.nn.functional import scaled_dot_product_attention


class TransformerBlock(nn.Module):
    def __init__(
            self,
            model_dim,
            num_heads,
            mlp_dim,
            dropout_p=0.0,
            is_causal=True,
            qkv_bias=False,
            head_dim=None,
        ):
        super().__init__()
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.attention = MultiheadSelfAttention(
            model_dim, 
            num_heads,
            dropout_p, 
            is_causal, 
            qkv_bias=qkv_bias,
            head_dim=head_dim,
        )
        self.mlp = MLP(model_dim, mlp_dim, model_dim, dropout_p=dropout_p)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TransformerAdaLNZeroBlock(TransformerBlock):
    def __init__(
            self, 
            model_dim, 
            num_heads, 
            mlp_dim, 
            dropout_p=0.0, 
            is_causal=True,
            head_dim=None,
        ):
        super().__init__(
            model_dim, 
            num_heads, 
            mlp_dim, 
            dropout_p, 
            is_causal,
            head_dim=head_dim,
        )
        self.norm1 = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(model_dim, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_dim, 6 * model_dim))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(condition).chunk(6, dim=-1)
        )
        attn_input = self.norm1(x) * (1 + scale_attn) + shift_attn
        x = x + gate_attn * self.attention(attn_input)
        mlp_input = self.norm2(x) * (1 + scale_mlp) + shift_mlp
        return x + gate_mlp * self.mlp(mlp_input)


class MLP(nn.Module):
    def __init__(
            self,
            input_dim,
            hidden_dim,
            output_dim,
            norm_fn=nn.Identity,
            activation_fn=nn.GELU,
            dropout_p=0.0,
        ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn(hidden_dim),
            activation_fn(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden_dim, output_dim),
            nn.Dropout(dropout_p),
        )

    def forward(self, x):
        return self.mlp(x)


class ActionEmbedder(nn.Module):
    def __init__(self, input_dim=10, hidden_dim=10, emb_dim=10, mlp_scale=4):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim) # just as in reference
        self.mlp = MLP(
            hidden_dim, 
            mlp_scale * emb_dim, 
            emb_dim, 
            activation_fn=nn.SiLU,
        )

    def forward(self, x):
        return self.mlp(self.input_proj(x))


class MultiheadSelfAttention(nn.Module):
    def __init__(
            self, 
            model_dim, 
            num_heads, 
            dropout_p=0.0, 
            is_causal=True,
            qkv_bias=False, 
            head_dim=None,
        ):
        super().__init__()
        self.num_heads = num_heads
        self.dropout_p = dropout_p
        self.is_causal = is_causal
        attention_dim = model_dim if head_dim is None else num_heads * head_dim
        self.qkv_proj = nn.Linear(model_dim, attention_dim * 3, bias=qkv_bias)
        self.out_proj = nn.Linear(attention_dim, model_dim)
        self.out_dropout = nn.Dropout(dropout_p)

    def forward(
            self, x: torch.Tensor,
        ) -> torch.Tensor:
        qkv = self.qkv_proj(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(t, "... t (h d) -> ... h t d", h=self.num_heads)
            for t in qkv
        )
        dropout_p = self.dropout_p if self.training else 0.0
        x = rearrange(
            scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=self.is_causal),
            "... h t d -> ... t (h d)",
        )
        return self.out_dropout(self.out_proj(x))
