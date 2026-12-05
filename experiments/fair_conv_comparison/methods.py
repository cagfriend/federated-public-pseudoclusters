"""Phase-2 wrapper ensuring FedMKD's server model matches the selected Conv backbone."""

from unittest.mock import patch

from experiments.fair_mlp_comparison import methods as mlp_methods
from experiments.fair_mlp_comparison.methods import (
    ADAPTIVE_V2_METHOD,
    ANCHORED_METHOD,
    FEDMKD_METHOD,
    HETERO_METHOD,
    METHODS,
    SELF_METHOD,
)

from .models import DEFAULT_ARCH, FairConvModel

__all__ = [
    'ADAPTIVE_V2_METHOD',
    'ANCHORED_METHOD',
    'FEDMKD_METHOD',
    'HETERO_METHOD',
    'METHODS',
    'SELF_METHOD',
    'train_case',
]


def train_case(
    method: str,
    seed: int,
    partition: str,
    cfg: dict,
    initial_models,
    initial_decoders,
    top_ks,
    inputs: dict,
    assessment: dict,
    edges,
    public_truth,
    *,
    arch: str = DEFAULT_ARCH,
    phase1_hook=None,
):
    """Delegate to fair_mlp_comparison.methods.train_case with FedMKD server using FairConvModel."""

    def _build_global(spec_width: int, input_dim: int = 28 * 28):
        return FairConvModel(spec_width, arch=arch, input_dim=input_dim)

    with patch.object(mlp_methods, 'FairMLPModel', _build_global):
        return mlp_methods.train_case(
            method,
            seed,
            partition,
            cfg,
            initial_models,
            initial_decoders,
            top_ks,
            inputs,
            assessment,
            edges,
            public_truth,
            phase1_hook=phase1_hook,
        )
