import torch
from torch import nn


class SIGReg(nn.Module):
    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        frequencies = torch.linspace(0, 3, knots)
        frequency_step = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * frequency_step)
        weights[[0, -1]] = frequency_step
        gaussian_cf = torch.exp(-frequencies.square() / 2)
        self.register_buffer("frequencies", frequencies)
        self.register_buffer("gaussian_cf", gaussian_cf)
        self.register_buffer("weights", weights * gaussian_cf)

    def forward(self, embeddings):
        # avoid autocast to bf16
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            embeddings = embeddings.float()
            proj_directions = torch.randn(
                embeddings.shape[-1], self.num_proj,
                device=embeddings.device, dtype=torch.float32,
            )
            proj_directions = proj_directions / proj_directions.norm(dim=0, keepdim=True)
            phases = (embeddings @ proj_directions).unsqueeze(-1) * self.frequencies
            real_error = phases.cos().mean(dim=0) - self.gaussian_cf
            imaginary_error = phases.sin().mean(dim=0)
            error = real_error.square() + imaginary_error.square()
            proj_statistics = (error @ self.weights) * embeddings.shape[0]
            return proj_statistics.mean()
