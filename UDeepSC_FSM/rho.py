"""Monotone scalar neural network for a single task and modality."""
import torch
from torch import nn
from torch.nn import functional as F


class RhoMapper(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.center = nn.Parameter(torch.linspace(-1.6, 1.6, width))
        self.slope = nn.Parameter(torch.full((width,), 9.))
        self.weight = nn.Parameter(torch.full((width,), -2.5))
        self.bias = nn.Parameter(torch.tensor(-2.))

    def forward(self, noise_std):
        # Positive input/output slopes guarantee monotonicity in noise.
        x = noise_std.reshape(-1, 1).clamp_min(1e-12).log()
        h = torch.sigmoid((x - self.center) * F.softplus(self.slope))
        return torch.sigmoid(h @ F.softplus(self.weight)[:, None] + self.bias)
