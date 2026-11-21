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

    def encode(self, images):
        """Images (B, T, C, H, W) -> embeddings (B, T, D)."""
        emb = self.emb_projector(self.encoder(rearrange(images, "b t c h w -> (b t) c h w")))
        return rearrange(emb, "(b t) d -> b t d", b=images.shape[0])

    def predict(self, emb, actions):
        """Embeddings (B, T, D) and actions (B, T, action_dim) -> predicted next embeddings (B, T, D)."""
        pred = self.predictor(emb, self.action_encoder(actions))
        pred = self.pred_projector(rearrange(pred, "b t d -> (b t) d"))
        return rearrange(pred, "(b t) d -> b t d", b=emb.shape[0])

    def forward(self, images, actions):
        """Images (B, T, C, H, W), actions (B, T, action_dim)."""
        context_len = images.shape[1] - self.num_preds
        emb = self.encode(images)
        return {"emb": emb, "pred": self.predict(emb[:, :context_len], actions[:, :context_len])}
