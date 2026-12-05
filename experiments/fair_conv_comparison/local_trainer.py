"""Shared local initialization and warm-up reusing fair_mlp_comparison's Phase-1 objective."""

import torch

from experiments.external_pilot.common import batches, model_digest
from experiments.fair_mlp_comparison.local_trainer import (
    clone_client_state,
    precompute_pixel_knn,
    shared_local_epoch,
    shared_local_step,
)

from .models import BilinearConvDecoder, DEFAULT_ARCH, FairConvModel

__all__ = [
    'clone_client_state',
    'precompute_pixel_knn',
    'shared_local_epoch',
    'shared_local_step',
    'warm_shared_conv_models',
]


def warm_shared_conv_models(cfg: dict, private: list[torch.Tensor], *, arch: str = DEFAULT_ARCH):
    """Build and pre-warm shared initial Conv (models, decoders, top_k, digests) before Round 1."""
    models, decoders, top_ks = [], [], []
    ae_epochs = int(cfg['ae_epochs'])
    for client, (width, priv_x) in enumerate(zip(cfg['widths'], private, strict=True)):
        torch.manual_seed(cfg['seed'] + 220 + client)
        model = FairConvModel(width, arch=arch, input_dim=priv_x.shape[1])
        decoder = BilinearConvDecoder(
            model.encoder.width,
            model.encoder.c1,
            model.encoder.c2,
            norm_mode=model.encoder.norm_mode,
            spatial=model.encoder.spatial,
        )
        top_k = precompute_pixel_knn(priv_x, k=int(cfg.get('knn_k', 5)))
        opt = torch.optim.Adam(
            list(model.encoder.parameters()) + list(decoder.parameters()),
            lr=cfg['ae_lr'],
        )
        for epoch in range(ae_epochs):
            order = batches(len(priv_x), cfg['ae_batch_size'], cfg['seed'] + 101 * client + epoch)
            shared_local_epoch(
                model, decoder, opt, priv_x, top_k, order,
                seed=cfg['seed'], client_idx=client, rnd=-(ae_epochs - epoch),
                mask_prob=cfg['mask_prob'], w_pos=cfg['w_pos'], w_rep=cfg['w_rep'],
            )
        models.append(model)
        decoders.append(decoder)
        top_ks.append(top_k)
    return models, decoders, top_ks, dict(
        encoder=model_digest([m.encoder for m in models]),
        decoder=model_digest(decoders),
        full_model=model_digest(models),
    )
