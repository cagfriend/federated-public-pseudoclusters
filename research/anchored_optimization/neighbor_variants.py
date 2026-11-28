"""Transport of ranked public neighbors and student-specific positive/negative pairs."""

import numpy as np
import torch
from torch.nn import functional as F

from experiments.relation_research.dense_wire import HEADER, decode_packet, encode_packet


def translated_features(client, public):
    images = public.reshape(-1, 1, 28, 28)
    padded = F.pad(images, (1, 1, 1, 1))
    average = .5 * client.model.encode(public)
    for row, col in ((0, 1), (1, 0), (1, 2), (2, 1)):
        view = padded[:, :, row:row + 28, col:col + 28].reshape_as(public)
        average += .125 * client.model.encode(view)
    return F.normalize(average, dim=1).numpy()


class VariantPairGraphTeacher:
    """Exchange public nearest-neighbor indices and distill a consensus triplet."""

    width = 8
    weight = .25
    margin = .10

    def __init__(self, variant="original"):
        self.variant = variant
        self.sent_bytes = 0

    def per_round_per_client_upper_bound(self, queries):
        return 2 * HEADER.size + 2 * (2 * queries * self.width + 2 * queries)

    def exchange_indices(self, indices, rnd, client, kind, transmit):
        if not transmit:
            return indices, 0
        payload = np.ascontiguousarray(indices, dtype='<u2').view(np.uint8)
        packet = encode_packet(payload, rnd, client, kind)
        decoded = decode_packet(packet, payload.shape, rnd, client, kind)
        self.sent_bytes += len(packet)
        return decoded.view('<u2'), len(packet)

    @torch.no_grad()
    def observe(self, client, public, rnd, transmit):
        z = translated_features(client, public)
        cosine = z @ z.T
        np.fill_diagonal(cosine, -np.inf)
        indices = np.argsort(-cosine, axis=1, kind='stable')[:, :self.width]
        return self.exchange_indices(indices, rnd, client.index, 8, transmit)

    def votes(self, graphs):
        count = len(graphs[0])
        scores = np.zeros((count, count), dtype=np.int16)
        rows = np.arange(count)[:, None]
        rank_weight = np.arange(self.width, 0, -1)
        for graph in graphs:
            np.add.at(scores, (rows, graph), 2 * rank_weight)
            np.add.at(scores, (graph, rows), rank_weight)
        np.fill_diagonal(scores, -1)
        return scores

    def choose(self, graphs, queries, candidates, rnd, client, transmit, own_graph=None):
        scores = self.votes(graphs)[queries]
        if own_graph is not None:
            local = self.votes([own_graph])[queries]
            proposals = np.argsort(-local, axis=1, kind='stable')[:, :3]
            scores = local + scores / len(graphs)
            if self.variant == 'top1':
                proposals = proposals[:, :1]
            if self.variant == 'mutual':
                # Restrict proposals to reciprocal Top-8 when available; fallback preserves old choices.
                reciprocal = np.any(own_graph[proposals] == queries[:, None, None], axis=2)
                has_reciprocal = reciprocal.any(axis=1)
                adjusted = np.take_along_axis(scores, proposals, axis=1).astype(float)
                adjusted[has_reciprocal[:, None] & ~reciprocal] = -np.inf
                ranks = adjusted.argmax(axis=1)
            else:
                ranks = np.take_along_axis(scores, proposals, axis=1).argmax(axis=1)
            positives = proposals[np.arange(len(queries)), ranks]
        else:
            positives = scores.argmax(axis=1)
        negative_scores = np.take_along_axis(scores, candidates, axis=1).astype(np.float64)
        negative_scores[candidates == positives[:, None]] = np.inf
        negatives = candidates[np.arange(len(queries)), negative_scores.argmin(axis=1)]
        pairs = np.column_stack((positives, negatives))
        return self.exchange_indices(pairs, rnd, client, 9, transmit)