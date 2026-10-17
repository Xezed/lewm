import torch
from torch import nn


class SIGReg(nn.Module):
    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        frequencies = torch.linspace(0, 3, knots)
        frequency_step = 3 / (knots - 1)
        quadrature_weights = torch.full((knots,), 2 * frequency_step)
        quadrature_weights[[0, -1]] = frequency_step
        gaussian_cf = torch.exp(-frequencies.square() / 2)
        self.register_buffer("frequencies", frequencies)
        self.register_buffer("gaussian_cf", gaussian_cf)
        self.register_buffer("integration_coefficients", quadrature_weights * gaussian_cf)

    def forward(self, embeddings):
        # keep both the projection and characteristic-function estimate in float32
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            embeddings = embeddings.float()
            projection_directions = torch.randn(
                embeddings.shape[-1], 
                self.num_proj,
                device=embeddings.device, 
                dtype=torch.float32,
            )
            projection_directions = projection_directions / projection_directions.norm(dim=0, keepdim=True)
            phases = (embeddings @ projection_directions).unsqueeze(-1) * self.frequencies
            real_error = phases.cos().mean(dim=0) - self.gaussian_cf
            imaginary_error = phases.sin().mean(dim=0)
            squared_error = real_error.square() + imaginary_error.square()
            projection_statistics = (squared_error @ self.integration_coefficients) * embeddings.shape[0]
            return projection_statistics.mean()
