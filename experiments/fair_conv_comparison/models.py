"""Heterogeneous convolutional encoder/decoder architectures for 28x28 grayscale clustering."""

import torch
from torch import nn
from torch.nn import functional as F

DEFAULT_ARCH = 'conv2_gn4_2448'

CONV_ARCHS = {
    'conv2_gn4_2448': dict(variant='conv2', norm_mode='gn4', small=(16, 32, 32), large=(24, 48, 64)),
    'conv2_gn4_3264': dict(variant='conv2', norm_mode='gn4', small=(16, 32, 32), large=(32, 64, 64)),
    'conv2_gn1_2448': dict(variant='conv2', norm_mode='gn1', small=(16, 32, 32), large=(24, 48, 64)),
    'stem_res_2448': dict(variant='stem_res', norm_mode='gn4', small=(16, 32, 32), large=(24, 48, 64)),
}


def _make_norm(norm_mode: str, channels: int) -> nn.Module:
    if norm_mode == 'gn1':
        return nn.GroupNorm(1, channels)
    if norm_mode == 'gn4':
        for groups in (4, 2, 1):
            if channels % groups == 0:
                return nn.GroupNorm(groups, channels)
    raise ValueError(f'Unsupported norm_mode={norm_mode!r} for channels={channels}')


def resolve_conv_spec(spec_width: int, arch: str = DEFAULT_ARCH) -> tuple[str, str, int, int, int]:
    """Map logical tier width (128/256 real, 32/64 smoke) to concrete Conv channels and latent dim."""
    if arch not in CONV_ARCHS:
        raise ValueError(f'Unknown Conv arch: {arch!r}. Available: {tuple(CONV_ARCHS)}')
    entry = CONV_ARCHS[arch]
    w = int(spec_width)
    if w <= 64:
        c1, c2, out_dim = (4, 8, 8) if w <= 32 else (8, 16, 16)
    elif w <= 128:
        c1, c2, out_dim = entry['small']
    else:
        c1, c2, out_dim = entry['large']
    return entry['variant'], entry['norm_mode'], c1, c2, out_dim


class ResidualConvBlock(nn.Module):
    """Lightweight 3x3 GroupNorm residual refinement block."""

    def __init__(self, channels: int, norm_mode: str = 'gn4'):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            _make_norm(norm_mode, channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            _make_norm(norm_mode, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.net(x))


class ConvEncoder(nn.Module):
    """Heterogeneous 2D convolutional encoder preserving the 7x7 spatial grid before projection."""

    def __init__(self, spec_width: int, arch: str = DEFAULT_ARCH, input_dim: int = 28 * 28):
        super().__init__()
        self.spec_width = int(spec_width)
        self.arch = arch
        self.input_dim = int(input_dim)
        self.side = int(round(self.input_dim ** 0.5))
        if self.side * self.side != self.input_dim or self.side % 4 != 0:
            raise ValueError(f'ConvEncoder expects square input_dim divisible by 4^2, got {input_dim}')

        variant, norm_mode, c1, c2, out_dim = resolve_conv_spec(self.spec_width, arch)
        self.variant = variant
        self.norm_mode = norm_mode
        self.c1 = c1
        self.c2 = c2
        self.width = out_dim
        self.spatial = self.side // 4

        if variant == 'conv2':
            layers = [
                nn.Conv2d(1, c1, 5, stride=2, padding=2),
                _make_norm(norm_mode, c1),
                nn.ReLU(),
                nn.Conv2d(c1, c2, 5, stride=2, padding=2),
                _make_norm(norm_mode, c2),
                nn.ReLU(),
                nn.Flatten(),
            ]
        elif variant == 'stem_res':
            layers = [
                nn.Conv2d(1, c1, 5, stride=2, padding=2),
                _make_norm(norm_mode, c1),
                nn.ReLU(),
                ResidualConvBlock(c1, norm_mode),
                nn.Conv2d(c1, c2, 3, stride=2, padding=1),
                _make_norm(norm_mode, c2),
                nn.ReLU(),
                ResidualConvBlock(c2, norm_mode),
                nn.Flatten(),
            ]
        else:
            raise ValueError(f'Unknown Conv variant: {variant!r}')

        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(c2 * self.spatial * self.spatial, out_dim)

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x.reshape(-1, 1, self.side, self.side)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encode_raw(x), dim=1, eps=1e-12)


class BilinearConvDecoder(nn.Module):
    """Spatial bilinear upsampling + Conv2d decoder avoiding ConvTranspose2d checkerboard artifacts."""

    def __init__(
        self,
        latent_dim: int,
        c1: int,
        c2: int,
        norm_mode: str = 'gn4',
        spatial: int = 7,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, c2 * spatial * spatial),
            nn.ReLU(),
            nn.Unflatten(1, (c2, spatial, spatial)),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(c2, c1, 5, padding=2),
            _make_norm(norm_mode, c1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(c1, 1, 5, padding=2),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).reshape(len(h), -1)


class FairConvModel(nn.Module):
    """Client model wrapping the shared Conv encoder plus SSL heads for external baselines."""

    def __init__(self, spec_width: int, arch: str = DEFAULT_ARCH, input_dim: int = 28 * 28):
        super().__init__()
        self.encoder = ConvEncoder(spec_width, arch=arch, input_dim=input_dim)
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
