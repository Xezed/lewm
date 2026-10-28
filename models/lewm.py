import torch
from einops import rearrange
from torch import nn

from .transformer import ActionEmbedder, MLP


class LeWM(nn.Module):
    def __init__(
        self,
        encoder,
        predictor,
        action_dim,
        model_dim=192,
        proj_hidden_dim=2048,
        action_hidden_dim=10,
        num_preds=1,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.num_preds = num_preds
        self.action_encoder = ActionEmbedder(action_dim, action_hidden_dim, model_dim)
        self.emb_projector = MLP(model_dim, proj_hidden_dim, model_dim, norm_fn=nn.BatchNorm1d)
        self.pred_projector = MLP(model_dim, proj_hidden_dim, model_dim, norm_fn=nn.BatchNorm1d)

    def forward(self, images, actions):
        """Images (B, T, C, H, W), actions (B, T, action_dim)."""

        batch_size, num_frames = images.shape[:2]
        context_len = num_frames - self.num_preds
        images = rearrange(images, "b t c h w -> (b t) c h w")
        emb = self.emb_projector(self.encoder(images))
        emb = rearrange(emb, "(b t) d -> b t d", b=batch_size)

        action_emb = self.action_encoder(actions[:, :context_len])
        pred = self.predictor(emb[:, :context_len], action_emb)
        pred = self.pred_projector(rearrange(pred, "b t d -> (b t) d"))
        pred = rearrange(pred, "(b t) d -> b t d", b=batch_size)

        return {"emb": emb, "pred": pred}
