"""Shared grayscale model, augmentation and paired MNIST preparation."""

import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.external_pilot.common import Encoder, SSLModel, batches
from experiments.quantity_heterogeneity.partition import partition_indices


class GraySSLModel(SSLModel):
    def __init__(self, width):
        nn.Module.__init__(self)
        self.encoder = Encoder(width, input_dim=28 * 28)
        self.projector = nn.Sequential(nn.Linear(width, 64), nn.ReLU(), nn.Linear(64, 32))
        self.predictor = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 32))


def augment_digits(images, seed):
    """Apply small translations and pixel noise to the external methods' views."""
    rng = torch.Generator(device=images.device).manual_seed(int(seed))
    padded = F.pad(images.reshape(-1, 1, 28, 28), (2, 2, 2, 2), mode='constant')
    shifts = torch.randint(5, (len(images), 2), generator=rng, device=images.device)
    cropped = torch.stack([padded[i, :, row:row+28, col:col+28]
                           for i, (row, col) in enumerate(shifts.tolist())]).reshape(len(images), -1)
    noise = torch.randn(cropped.shape, generator=rng, device=images.device, dtype=images.dtype)
    return (cropped + .02 * noise).clamp_(0, 1)


def load_images(root, download, smoke):
    if smoke:
        rng = torch.Generator().manual_seed(5001)
        prototypes = torch.randint(20, 230, (10, 28, 28), generator=rng)

        def samples(size):
            labels = torch.arange(size) % len(prototypes)
            noise = torch.randint(-35, 36, (size, 28, 28), generator=rng)
            return (prototypes[labels] + noise).clamp(0, 255).to(torch.uint8), labels

        return (*samples(800), *samples(240))

    from torchvision.datasets import MNIST

    train = MNIST(root, train=True, download=download)
    test = MNIST(root, train=False, download=download)
    return train.data, train.targets, test.data, test.targets


def warm_models(cfg, private):
    models = []
    for client, (width, images) in enumerate(zip(cfg['widths'], private, strict=True)):
        torch.manual_seed(cfg['seed'] + 220 + client)
        model = GraySSLModel(width)
        decoder = nn.Linear(width, images.shape[1])
        optimizer = torch.optim.Adam(list(model.encoder.parameters()) + list(decoder.parameters()), lr=cfg['ae_lr'])
        for epoch in range(cfg['ae_epochs']):
            for ids in batches(len(images), cfg['local_batch'], cfg['seed'] + 101 * client + epoch):
                inputs = images[ids]
                optimizer.zero_grad()
                reconstruction = torch.sigmoid(decoder(F.relu(model.encoder.linear(inputs))))
                F.mse_loss(reconstruction, inputs).backward()
                optimizer.step()
        models.append(model)
    return models


def prepare(cfg, partition, data):
    images, labels, test_images, test_labels = data
    seed = cfg['seed']
    order = np.random.default_rng(np.random.SeedSequence([seed, 510])).permutation(len(labels))
    public_ids = order[:cfg['public_size']]
    private_pool = order[cfg['public_size']:cfg['public_size'] + sum(cfg['capacities'])]
    _, private_offsets, diagnostics = partition_indices(labels[private_pool].numpy(), 0, len(cfg['widths']),
                                                        seed, partition, cfg['capacities'])
    private_ids = [private_pool[ids] for ids in private_offsets]
    test_ids = np.random.default_rng(np.random.SeedSequence([seed, 511])).permutation(len(test_labels))[:cfg['test_size']]

    def flatten(batch):
        return batch.flatten(1).float().div_(255)

    private = [flatten(images[ids]) for ids in private_ids]
    train = dict(private=private, public=flatten(images[public_ids]))
    evaluation = dict(test=flatten(test_images[test_ids]), truth=test_labels[test_ids])
    ids = dict(public=public_ids.tolist(), private=[p.tolist() for p in private_ids], test=test_ids.tolist())
    inputs = hashlib.sha256()
    for tensor in (*private, train['public'], evaluation['test'], evaluation['truth']):
        inputs.update(tensor.numpy().tobytes())
    provenance = dict(ids=ids, partition=diagnostics, inputs_sha256=inputs.hexdigest())
    return warm_models(cfg, private), train, evaluation, provenance
