"""Auxiliary teacher distributions on the existing public graph."""

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch.nn import functional as F

from experiments.mnist_dense_teacher.run import distribution
from experiments.mnist_trainable_relations.engine import fit_clusters
from experiments.relation_research.dense_wire import HEADER, encode_packet, decode_packet


NEIGHBORS = 15
NEIGHBOR_MSG, AUGMENTED_MSG, CENTERED_MSG, BALANCED_MSG = 4, 5, 6, 7


def pack_nibbles(codes):
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).astype(np.uint8)


def unpack_nibbles(payload):
    values = np.empty((len(payload), payload.shape[1] * 2), dtype=np.uint8)
    values[:, ::2] = payload & 15
    values[:, 1::2] = payload >> 4
    return values


def private_neighborhood(client, private, public, queries, candidates):
    z = client.model.encode(public).numpy()
    train = client.model.encode(private).numpy()
    cosine = z @ train.T
    count = min(NEIGHBORS, len(private))
    neighbors = np.argpartition(-cosine, count - 1, axis=1)[:, :count]
    starts = np.arange(0, (len(public) + 1) * count, count)
    graph = csr_matrix((np.ones(neighbors.size, dtype=np.uint8), neighbors.ravel(), starts),
                       shape=cosine.shape)
    overlaps = (graph[queries] @ graph.T).toarray()
    selected = overlaps[np.arange(len(queries))[:, None], candidates]
    return np.rint(selected * (15.0 / count)).astype(np.uint8)


def translated_features(client, public):
    images = public.reshape(-1, 1, 28, 28)
    padded = F.pad(images, (1, 1, 1, 1))
    average = .5 * client.model.encode(public)
    for row, col in ((0, 1), (1, 0), (1, 2), (2, 1)):
        view = padded[:, :, row:row + 28, col:col + 28].reshape_as(public)
        average += .125 * client.model.encode(view)
    return F.normalize(average, dim=1).numpy()


def cosine_codes(z, queries, candidates):
    cosine = (z[queries] @ z.T)[np.arange(len(queries))[:, None], candidates]
    return np.rint((np.clip(cosine, -1, 1) + 1) * 127.5).astype(np.uint8)


def scaled_payload(code):
    values = code.astype(np.uint16)
    low = values.min(axis=1, keepdims=True)
    span = values.max(axis=1, keepdims=True) - low
    bins = (15 * (values - low) + span // 2) // np.maximum(span, 1)
    return np.concatenate((low, span, pack_nibbles(bins)), axis=1).astype(np.uint8)


def restore_scaled(payload):
    low = payload[:, :1].astype(np.uint16)
    span = payload[:, 1:2].astype(np.uint16)
    return low + (unpack_nibbles(payload[:, 2:]) * span + 7) // 15


class AuxiliaryTeacher:
    def __init__(self, mode, weight=.25):
        self.mode = mode
        self.weight = weight
        self.sent_bytes = 0
        self.centers = {}

    def per_packet_upper_bound(self, queries, width, classes):
        if self.mode == 'balanced':
            return HEADER.size + 2 * queries * classes
        scales = 0 if self.mode == 'neighbors' else 2
        return HEADER.size + queries * (width // 2 + scales)

    def balanced_membership(self, client, public, rnd):
        z = client.model.encode(public)
        z = F.normalize(z - z.mean(dim=0), dim=1).numpy()
        if (rnd - 1) % 5 == 0:
            centers = fit_clusters(z, client.cfg, client.index).cluster_centers_.astype(np.float64)
            self.centers[client.index] = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        q = distribution((z @ self.centers[client.index].T) / .12)
        for _ in range(20):
            q /= q.sum(axis=0, keepdims=True)
            q /= q.sum(axis=1, keepdims=True)
        return np.rint(q * 255).astype(np.uint8)

    @torch.no_grad()
    def __call__(self, client, private, public, queries, candidates, rnd, *, transmit):
        if self.mode == 'neighbors':
            codes = private_neighborhood(client, private, public, queries, candidates)
            payload = pack_nibbles(codes)
            kind = NEIGHBOR_MSG
        elif self.mode == 'translated':
            codes = cosine_codes(translated_features(client, public), queries, candidates)
            payload = scaled_payload(codes)
            kind = AUGMENTED_MSG
        elif self.mode == 'centered':
            z = client.model.encode(public)
            z = z - z.mean(dim=0)
            variance = z.square().mean(dim=0)
            z = F.normalize(z / (variance + variance.mean().clamp_min(1e-8)).pow(.25), dim=1)
            payload = scaled_payload(cosine_codes(z.numpy(), queries, candidates))
            kind = CENTERED_MSG
        else:
            payload = self.balanced_membership(client, public, rnd)
            kind = BALANCED_MSG
        sent = 0
        if transmit:
            packet = encode_packet(payload, rnd, client.index, kind)
            payload = decode_packet(packet, payload.shape, rnd, client.index, kind)
            sent = len(packet)
            self.sent_bytes += sent
        if self.mode == 'neighbors':
            scores = unpack_nibbles(payload).astype(np.float64) / (15 * .15)
        elif self.mode == 'balanced':
            q = payload.astype(np.float64)
            q /= q.sum(axis=1, keepdims=True)
            scores = np.sum(q[queries, None] * q[candidates], axis=2) / .10
        else:
            scores = restore_scaled(payload).astype(np.float64) / (127.5 * .10)
        return distribution(scores), sent


class PairGraphTeacher:
    """Exchange public nearest-neighbor indices and distill a consensus triplet."""

    width = 8
    weight = .25
    margin = .10

    def __init__(self, anchored=False):
        self.anchored = anchored
        self.sent_bytes = 0

    def per_packet_upper_bound(self, queries, width, classes):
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
        if self.anchored and own_graph is not None:
            local = self.votes([own_graph])[queries]
            proposals = np.argsort(-local, axis=1, kind='stable')[:, :3]
            scores = local + scores / len(graphs)
            ranks = np.take_along_axis(scores, proposals, axis=1).argmax(axis=1)
            positives = proposals[np.arange(len(queries)), ranks]
        else:
            positives = scores.argmax(axis=1)
        negative_scores = np.take_along_axis(scores, candidates, axis=1).astype(np.float64)
        negative_scores[candidates == positives[:, None]] = np.inf
        negatives = candidates[np.arange(len(queries)), negative_scores.argmin(axis=1)]
        pairs = np.column_stack((positives, negatives))
        return self.exchange_indices(pairs, rnd, client, 9, transmit)
