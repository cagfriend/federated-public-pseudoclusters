"""Unified 2-layer pure-MLP encoder/decoder models (no convolutional layers)."""

import torch
from torch import nn
from torch.nn import functional as F


class MLP2Encoder(nn.Module):
    """Two-layer heterogeneous MLP encoder ending in L2-normalized embeddings."""

    def __init__(self, spec_width: int, input_dim: int = 28 * 28):
        super().__init__()
        self.spec_width = int(spec_width)
        self.hidden_dim = 2 * self.spec_width
        self.width = max(8, self.spec_width // 4)
        self.fc1 = nn.Linear(input_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.width)

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encode_raw(x), dim=1, eps=1e-12)


class MLP2Decoder(nn.Module):
    """Symmetric two-layer MLP decoder reconstructing pixels from encoder pre-norm activations."""

    def __init__(self, latent_dim: int, hidden_dim: int, output_dim: int = 28 * 28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class FairMLPModel(nn.Module):
    """Client model carrying the shared 2-layer MLP encoder plus SSL heads for external baselines."""

    def __init__(self, spec_width: int, input_dim: int = 28 * 28):
        super().__init__()
        self.encoder = MLP2Encoder(spec_width, input_dim=input_dim)
        out_dim = self.encoder.width
        self.projector = nn.Sequential(
            nn.Linear(out_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        self.predictor = nn.Sequential(
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(x))
