"""Identical local private trainer (DAE + pixel-kNN spectral affinity) shared by all methods."""

import copy

import numpy as np
import torch
from torch.nn import functional as F

from experiments.external_pilot.common import batches, model_digest

from .models import FairMLPModel, MLP2Decoder


@torch.no_grad()
def precompute_pixel_knn(private_x: torch.Tensor, k: int = 5) -> torch.Tensor:
    """Compute unsupervised top-k cosine neighbors in input pixel space for local affinity."""
    if len(private_x) <= 1:
        return torch.zeros((len(private_x), 1), dtype=torch.long)
    k_eff = min(k, len(private_x) - 1)
    normed = F.normalize(private_x, dim=1, eps=1e-12)
    sim = normed @ normed.T
    sim.fill_diagonal_(-2.0)
    return sim.topk(k_eff, dim=1).indices


def shared_local_step(
    model: FairMLPModel,
    decoder: MLP2Decoder,
    optimizer: torch.optim.Optimizer,
    private_x: torch.Tensor,
    top_k: torch.Tensor,
    ids,
    step_seed: int,
    neighbor_slot: int,
    *,
    mask_prob: float = 0.2,
    w_pos: float = 0.4,
    w_rep: float = 0.1,
) -> dict:
    """Execute one identical private minibatch update on (encoder, decoder)."""
    model.train()
    decoder.train()
    x = private_x[ids]
    gen = torch.Generator(device=x.device).manual_seed(int(step_seed))
    mask = (torch.rand(x.shape, generator=gen, device=x.device) > mask_prob).to(x.dtype)
    x_noisy = x * mask

    optimizer.zero_grad(set_to_none=True)
    raw_h = model.encoder.encode_raw(x_noisy)
    rec_loss = F.mse_loss(torch.sigmoid(decoder(raw_h)), x)
    loss = rec_loss

    pos_val = 0.0
    rep_val = 0.0
    if (w_pos > 0.0 or w_rep > 0.0) and len(x) > 4:
        nb_col = neighbor_slot % top_k.shape[1]
        nb = private_x[top_k[ids, nb_col]]
        z_clean = model.encode(x)
        z_nb = model.encode(nb)
        pos_loss = (1.0 - (z_clean * z_nb).sum(dim=1)).mean()
        gram = z_clean @ z_clean.T
        off_diag = ~torch.eye(len(x), dtype=torch.bool, device=x.device)
        rep_loss = gram[off_diag].pow(2).mean()
        loss = loss + w_pos * pos_loss + w_rep * rep_loss
        pos_val = float(pos_loss.detach())
        rep_val = float(rep_loss.detach())

    loss.backward()
    optimizer.step()
    return dict(
        total=float(loss.detach()),
        rec=float(rec_loss.detach()),
        pos=pos_val,
        rep=rep_val,
        n=len(x),
    )


def shared_local_epoch(
    model: FairMLPModel,
    decoder: MLP2Decoder,
    optimizer: torch.optim.Optimizer,
    private_x: torch.Tensor,
    top_k: torch.Tensor,
    order,
    seed: int,
    client_idx: int,
    rnd: int,
    *,
    mask_prob: float = 0.2,
    w_pos: float = 0.4,
    w_rep: float = 0.1,
) -> dict:
    """Run one full shuffled epoch of the exact identical local update function."""
    tot = rec = pos = rep = 0.0
    count = 0
    for step, ids in enumerate(order):
        step_seed = (int(seed) * 1000003 + int(rnd) * 10007 + int(client_idx) * 193 + step) & 0x7FFFFFFF
        stats = shared_local_step(
            model, decoder, optimizer, private_x, top_k, ids,
            step_seed=step_seed,
            neighbor_slot=rnd + step,
            mask_prob=mask_prob,
            w_pos=w_pos,
            w_rep=w_rep,
        )
        n = stats['n']
        tot += stats['total'] * n
        rec += stats['rec'] * n
        pos += stats['pos'] * n
        rep += stats['rep'] * n
        count += n
    denom = max(1, count)
    return dict(total=tot / denom, rec=rec / denom, pos=pos / denom, rep=rep / denom)


def warm_shared_models(cfg: dict, private: list[torch.Tensor]):
    """Build and pre-warm shared initial (models, decoders, top_k, optimizers) before Round 1."""
    models, decoders, top_ks = [], [], []
    ae_epochs = int(cfg['ae_epochs'])
    for client, (width, priv_x) in enumerate(zip(cfg['widths'], private, strict=True)):
        torch.manual_seed(cfg['seed'] + 220 + client)
        model = FairMLPModel(width, input_dim=priv_x.shape[1])
        decoder = MLP2Decoder(model.encoder.width, model.encoder.hidden_dim, output_dim=priv_x.shape[1])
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


def clone_client_state(models, decoders, cfg):
    """Deep-copy identical initial models & decoders and build matching private optimizers."""
    m_copy = copy.deepcopy(models)
    d_copy = copy.deepcopy(decoders)
    opts = [
        torch.optim.Adam(list(m.encoder.parameters()) + list(d.parameters()), lr=cfg['ae_lr'])
        for m, d in zip(m_copy, d_copy, strict=True)
    ]
    return m_copy, d_copy, opts
