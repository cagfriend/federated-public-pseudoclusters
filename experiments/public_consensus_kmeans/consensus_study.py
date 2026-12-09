"""Adaptive public k-NN consensus (nearest-centroid v2) and paired MNIST controls.

Run consensus_anchor_adaptive_v2_nearest by default. It upgrades pooled k-NN consensus with
leave-one-out cross-client graph agreement weighting, mutual-kNN + multi-client support
filtering, and NJW row-normalized nearest-centroid spectral partitioning, while selecting
private KMeans or public consensus anchoring independently at each client via coverage TV
gating. By default, the primary method uses a stabilized public distillation step size
(1e-4) and zero-communication local public-pool autoencoder anchoring, and reports
decoupled evaluation metrics (repr_test, priv_pub_kmeans, delivered_proto,
global_private_consensus) alongside the legacy private-fit KMeans readout.
The paired controls share identical initial models, data splits, and schedules:
  - anchored_stateless: original stateless 8-bit rotating method (private KMeans reset).
  - consensus_anchor_knn: fixed consensus reset (unweighted pooled k-NN + unnormalized spectral).
  - consensus_anchor_adaptive: v1 adaptive baseline (unweighted consensus + TV gating).
  - consensus_anchor_adaptive_v2: historical equal-capacity v2.
  - consensus_anchor_adaptive_v2_nearest: primary nearest-centroid v2 (pub_lr=1e-4 + public AE anchor).
  - consensus_anchor_cos: dense 512x512 public cosine consensus control.
"""
import argparse
import copy
import itertools
import json
import os

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.manifold import spectral_embedding
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT_DIR / 'data'
RESULTS_DIR = ROOT_DIR / 'results'

from experiments.external_pilot.common import batches, model_digest  # noqa: E402
from experiments.external_pilot.evaluate import scores as cluster_scores  # noqa: E402
from experiments.external_pilot.prepare import read, sha, write  # noqa: E402
from experiments.mnist_cold_start.run import config as cold_config, evaluation_rounds  # noqa: E402
from experiments.mnist_dense_teacher import run as dense  # noqa: E402
from experiments.mnist_external_comparison.data import load_images, prepare  # noqa: E402
from experiments.mnist_external_comparison.run import save_csv  # noqa: E402
from experiments.mnist_soft_teacher.run import configure_threads, distances  # noqa: E402
from experiments.mnist_trainable_relations.engine import Client  # noqa: E402
from experiments.public_budget.student import schedule_digest, selected_edges  # noqa: E402
from experiments.public_scaling.certification import make_matching  # noqa: E402
from experiments.relation_research.dense_wire import decode_packet, encode_packet  # noqa: E402
from experiments.relation_research.rotating_transport import Ledger, RoutedPairs  # noqa: E402
from experiments.relation_research.stateless_8bit_study import (  # noqa: E402
    TEMPERATURE,
    derive_fixed_edge_target_uint8,
    fit_private_clusters,
)

ADAPTIVE_METHOD = 'consensus_anchor_adaptive'
ADAPTIVE_V2_METHOD = 'consensus_anchor_adaptive_v2'
PRIMARY_METHOD = 'consensus_anchor_adaptive_v2_nearest'
V2_METHODS = (ADAPTIVE_V2_METHOD, PRIMARY_METHOD)
ADAPTIVE_METHODS = (ADAPTIVE_METHOD, *V2_METHODS)
KNN_METHODS = ('consensus_anchor_knn', *ADAPTIVE_METHODS)
METHODS = ('anchored_stateless', *KNN_METHODS, 'consensus_anchor_cos')
COVERAGE_THRESHOLD = 0.25
ADAPTIVE_ANCHOR_WEIGHT = 0.25
CENTER_PERIOD = 5
PRIMARY_PUBLIC_DISTILL_LR = 1e-4
LEGACY_PUBLIC_DISTILL_LR = 1e-3


class ExtendedStatelessWire:
    """Lossless uint8 packet codec tracking consensus control/geometry packets."""

    TAG_BY_KIND = {
        1: ('client_to_leader', 'dense_up'),
        2: ('client_to_leader', 'dense_up'),
        3: ('leader_to_client', 'dense_down'),
        10: ('leader_to_client', 'edge_down'),
        11: ('leader_to_client', 'consensus_down'),
        12: ('client_to_leader', 'consensus_up'),
    }

    def __init__(self, ledger):
        self.ledger = ledger

    def __call__(self, array, rnd, client, kind):
        if kind not in self.TAG_BY_KIND:
            raise ValueError(f'Unexpected packet kind: {kind}')
        packet = encode_packet(array, rnd, client, kind)
        decoded = decode_packet(packet, array.shape, rnd, client, kind)
        direction, tag = self.TAG_BY_KIND[kind]
        src, dst = (client, self.ledger.leader) if direction == 'client_to_leader' else (self.ledger.leader, client)
        self.ledger.add(len(packet), src, dst, tag)
        return decoded, len(packet)


def balanced_partition(features, classes, seed, iterations=5):
    """Equal-cardinality assignment on normalized public spectral embeddings."""
    centers = KMeans(n_clusters=classes, n_init=10, max_iter=100, random_state=seed).fit(features).cluster_centers_
    counts = np.full(classes, len(features) // classes, dtype=int)
    counts[:len(features) % classes] += 1
    slots = np.repeat(np.arange(classes), counts)
    labels = None
    for _ in range(iterations):
        sq_dist = (features ** 2).sum(axis=1, keepdims=True) + (centers ** 2).sum(axis=1) - 2.0 * (features @ centers.T)
        rows, cols = linear_sum_assignment(sq_dist[:, slots])
        updated = np.empty(len(features), dtype=np.uint8)
        updated[rows] = slots[cols]
        if labels is not None and np.array_equal(updated, labels):
            break
        labels = updated
        centers = np.stack([features[labels == k].mean(axis=0) for k in range(classes)])
    return labels


def spectral_partition(graph, classes, seed, row_norm=False, *, equal_capacity=True):
    """Partition a spectral embedding, optionally with equal-capacity assignment."""
    embedding = spectral_embedding(
        graph, n_components=classes, random_state=seed, drop_first=False, eigen_solver='arpack',
    )
    if row_norm:
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        embedding = embedding / np.maximum(norms, 1e-12)
    if equal_capacity:
        return balanced_partition(embedding, classes, seed)
    labels = KMeans(n_clusters=classes, n_init=10, max_iter=100,
                    random_state=seed).fit_predict(embedding)
    if np.unique(labels).size != classes:
        raise ValueError('The public partition has an empty cluster')
    return labels.astype(np.uint8)


def balanced_spectral(graph, classes, seed, row_norm=False):
    """Partition a spectral embedding into balanced slots."""
    return spectral_partition(graph, classes, seed, row_norm)


def knn_consensus_graph(pair_teacher, graphs):
    """Symmetrize PairGraph rank votes with a tiny uniform bridge to guarantee connectedness."""
    raw = pair_teacher.votes(graphs).clip(min=0).astype(np.float64)
    np.fill_diagonal(raw, 0.0)
    sym = 0.5 * (raw + raw.T)
    scale = max(float(sym.max()), 1.0)
    bridge = sym / scale + 1e-4
    np.fill_diagonal(bridge, 0.0)
    return bridge


def loo_mutual_knn_consensus_graph(graphs):
    """LOO-agreement weighted mutual-kNN + multi-client-supported consensus affinity graph."""
    count = len(graphs[0])
    num_clients = len(graphs)
    width = graphs[0].shape[1]
    rows = np.arange(count)[:, None]
    rank_weight = np.arange(width, 0, -1, dtype=np.float64)

    client_sym, client_mut, client_bin = [], [], []
    for graph in graphs:
        directed = np.zeros((count, count), dtype=np.float64)
        np.add.at(directed, (rows, graph), 2.0 * rank_weight)
        np.add.at(directed, (graph, rows), rank_weight)
        np.fill_diagonal(directed, 0.0)
        client_sym.append(0.5 * (directed + directed.T))

        rank_mat = np.zeros((count, count), dtype=np.float64)
        rank_mat[rows, graph] = rank_weight
        client_mut.append(np.minimum(rank_mat, rank_mat.T))

        undir = np.zeros((count, count), dtype=np.float64)
        undir[rows, graph] = 1.0
        client_bin.append(np.maximum(undir, undir.T))

    # Downweight degenerate clients whose public kNN topology disagrees with the LOO ensemble.
    flat_norm = []
    for mat in client_sym:
        vec = mat.ravel()
        flat_norm.append(vec / max(float(np.linalg.norm(vec)), 1e-12))
    total_norm = sum(flat_norm)
    weights = []
    for vec in flat_norm:
        loo = total_norm - vec
        loo_scale = max(float(np.linalg.norm(loo)), 1e-12)
        sim = max(float(np.dot(vec, loo) / loo_scale), 0.0)
        weights.append(sim * sim)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights] if w_sum > 0.0 else [1.0 / num_clients] * num_clients

    support = sum(client_bin)
    min_support = 2.0 if num_clients >= 2 else 1.0
    total_mut = sum(w * mat for w, mat in zip(weights, client_mut))
    total_sym = sum(w * mat for w, mat in zip(weights, client_sym)) * (support >= min_support)

    mut_scale = max(float(total_mut.max()), 1.0)
    sym_scale = max(float(total_sym.max()), 1.0)
    combined = 0.5 * (total_mut / mut_scale) + 0.5 * (total_sym / sym_scale) + 1e-4
    np.fill_diagonal(combined, 0.0)
    return combined


@torch.no_grad()
def encode_full_cosine_triu(client, public):
    """Quantize the upper triangle of a client's NxN public cosine similarity matrix to uint8."""
    z = client.model.encode(public).cpu().numpy().astype(np.float64)
    cosine = (z @ z.T).clip(-1.0, 1.0)
    triu = np.triu_indices(len(public), 1)
    return np.rint((cosine[triu] + 1.0) * 127.5).astype(np.uint8).reshape(1, -1)


def decode_full_cosine_geometry(triu_bytes, count):
    """Reconstruct dense row-normalized cosine geometry matrix from quantized upper triangle."""
    logits = np.full((count, count), -1e9, dtype=np.float64)
    rows, cols = np.triu_indices(count, 1)
    vals = triu_bytes.ravel().astype(np.float64) / 127.5 - 1.0
    logits[rows, cols] = vals
    logits[cols, rows] = vals
    geom = dense.distribution(logits / TEMPERATURE)
    sym = 0.5 * (geom + geom.T)
    np.fill_diagonal(sym, 0.0)
    return sym


@torch.no_grad()
def fit_consensus_anchored_clusters(client, private, public, consensus_labels, anchor_weight=1.0, em_steps=5):
    """Initialize K centers in client space from public consensus labels, then run public-anchored EM."""
    z_priv = client.model.encode(private).double().numpy()
    z_pub = client.model.encode(public).double().numpy()
    classes = client.cfg['classes']
    labels_pub = np.asarray(consensus_labels, dtype=np.int64).ravel()

    pub_sums = np.zeros((classes, z_pub.shape[1]), dtype=np.float64)
    pub_counts = np.bincount(labels_pub, minlength=classes).astype(np.float64)
    np.add.at(pub_sums, labels_pub, z_pub)
    if np.any(pub_counts == 0):
        raise ValueError('Empty cluster in consensus public partition')
    centers = pub_sums / pub_counts[:, None]

    for _ in range(em_steps):
        assign_priv = distances(z_priv, centers).argmin(axis=1)
        priv_sums = np.zeros_like(pub_sums)
        priv_counts = np.bincount(assign_priv, minlength=classes).astype(np.float64)
        np.add.at(priv_sums, assign_priv, z_priv)
        updated = (priv_sums + anchor_weight * pub_sums) / (priv_counts[:, None] + anchor_weight * pub_counts[:, None])
        if np.allclose(updated, centers, atol=1e-7, rtol=1e-6):
            centers = updated
            break
        centers = updated

    combined = np.vstack([z_priv, z_pub])
    nearest = np.partition(distances(combined, centers), 1, axis=1)[:, :2]
    temperature = max(float(np.median(nearest[:, 1] - nearest[:, 0])) / np.log(4.0), 1e-8)
    return centers, temperature


def coverage_distance(private_features, public_features, public_labels, classes):
    """Compare cluster frequencies using the same public prototypes for both sets."""
    centers = np.stack([
        public_features[public_labels == index].mean(axis=0) for index in range(classes)
    ])

    def frequencies(features):
        nearest = distances(features, centers).argmin(axis=1)
        return np.bincount(nearest, minlength=classes) / len(nearest)

    return float(0.5 * np.abs(frequencies(private_features) - frequencies(public_features)).sum())


@torch.no_grad()
def client_coverage_distance(client, private, public, public_labels):
    return coverage_distance(
        client.model.encode(private).double().numpy(),
        client.model.encode(public).double().numpy(),
        public_labels,
        client.cfg['classes'],
    )


@torch.no_grad()
def diagnose_public_teacher(membership_arrays, consensus_labels, public_truth, edges, classes):
    """Measure semantic quality & cross-client alignment on the public pool (eval-only, never used in training)."""
    truth = np.asarray(public_truth, dtype=np.int64)
    left, right = edges.T
    same_true = (truth[left] == truth[right])

    probs = []
    co_scores = []
    for mem in membership_arrays:
        q = mem.astype(np.float64)
        tot = q.sum(axis=1, keepdims=True)
        q = np.divide(q, tot, out=np.full_like(q, 1.0 / q.shape[1]), where=tot != 0)
        probs.append(q)
        co_scores.append((q[left] * q[right]).sum(axis=1))

    mean_co = np.mean(co_scores, axis=0)
    same_co = float(mean_co[same_true].mean()) if same_true.any() else 0.0
    diff_co = float(mean_co[~same_true].mean()) if (~same_true).any() else 0.0

    top_k = max(1, int(np.sum(same_true)))
    top_idx = np.argsort(-mean_co)[:top_k]
    co_edge_prec = float(same_true[top_idx].mean())

    # Direct column agreement before permutation: only meaningful if cluster IDs align across clients.
    pair_agrees = []
    for i in range(len(probs)):
        for j in range(i + 1, len(probs)):
            pair_agrees.append(float((probs[i].argmax(axis=1) == probs[j].argmax(axis=1)).mean()))

    diag = dict(
        public_co_same_mean=same_co,
        public_co_diff_mean=diff_co,
        public_co_gap=same_co - diff_co,
        public_co_top_prec=co_edge_prec,
        cross_client_slot_agree=float(np.mean(pair_agrees)) if pair_agrees else 1.0,
        consensus_pub_acc=None,
        consensus_pub_nmi=None,
        consensus_pub_ari=None,
    )
    if consensus_labels is not None:
        y_pub = np.asarray(consensus_labels, dtype=np.int64)
        cs = cluster_scores(truth, y_pub, classes)
        diag['consensus_pub_acc'] = float(cs['acc'])
        diag['consensus_pub_nmi'] = float(normalized_mutual_info_score(truth, y_pub))
        diag['consensus_pub_ari'] = float(adjusted_rand_score(truth, y_pub))
    return diag


def stateless_baseline_upper_bound(rounds, period):
    """Exact 8-bit anchored_stateless upper bound from stateless_8bit_study.py."""
    switches = sum(1 for r in range(2, rounds + 1) if ((r - 1) // period) % 6 != ((r - 2) // period) % 6)
    per_client = 62512 + 272 + (16 + 512 * 8 * 2) + (16 + 256 * 2 * 2)
    return rounds * 5 * per_client + switches * 1024


def knn_consensus_upper_bound(rounds, rotation_period, global_period, public_size):
    refreshes = (rounds - 1) // global_period + 1
    consensus_down = refreshes * 5 * (16 + public_size)
    return stateless_baseline_upper_bound(rounds, rotation_period) + consensus_down


def source_fingerprints():
    """Hash local code plus imported read-only modules."""
    files = {Path(__file__).resolve()}
    for name, module in list(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if path and name.startswith('experiments.'):
            candidate = Path(path).resolve()
            if candidate.suffix == '.py' and candidate.is_file():
                files.add(candidate)
    out = {}
    for path in sorted(files):
        if path.is_relative_to(ROOT_DIR):
            out[path.relative_to(ROOT_DIR).as_posix()] = sha(path)
    return out


def _summarize_metric_list(metric_list):
    return dict(
        acc_pct=100.0 * float(np.mean([m['acc'] for m in metric_list])),
        worst_acc_pct=100.0 * float(min(m['acc'] for m in metric_list)),
        nmi=float(np.mean([m['nmi'] for m in metric_list])),
        ari=float(np.mean([m['ari'] for m in metric_list])),
    )


@torch.no_grad()
def evaluate_decoupled(clients, private, public, assessment, fits, last_consensus,
                       seed, anchor_weight, private_labels=None):
    """Evaluate representation quality and delivered clustering without Non-IID missing-class bias."""
    truth = assessment['truth'].numpy()
    test_x = assessment['test']
    classes = clients[0].cfg['classes']
    repr_test_list, priv_pub_list, delivered_proto_list, glob_cons_preds = [], [], [], []

    for i, (c, x) in enumerate(zip(clients, private, strict=True)):
        z_priv = c.model.encode(x).double().numpy()
        z_pub = c.model.encode(public).double().numpy()
        z_test = c.model.encode(test_x).double().numpy()

        km_test = KMeans(n_clusters=classes, n_init=20, max_iter=300, random_state=seed + 101 * i)
        repr_test_list.append(cluster_scores(truth, km_test.fit_predict(z_test), classes))

        km_pp = KMeans(n_clusters=classes, n_init=20, max_iter=300, random_state=seed + 101 * i).fit(
            np.vstack([z_priv, z_pub])
        )
        priv_pub_list.append(cluster_scores(truth, km_pp.predict(z_test), classes))

        if fits[i] is not None:
            delivered_proto_list.append(
                cluster_scores(truth, distances(z_test, fits[i][0]).argmin(axis=1), classes)
            )
        if private_labels is not None and last_consensus is not None:
            cons_centers, _ = fit_consensus_anchored_clusters(
                c, x, public, last_consensus, anchor_weight=anchor_weight, em_steps=5,
            )
            glob_cons_preds.append(distances(z_priv, cons_centers).argmin(axis=1))

    out = dict(
        repr_test=_summarize_metric_list(repr_test_list),
        priv_pub_kmeans=_summarize_metric_list(priv_pub_list),
    )
    if delivered_proto_list:
        out['delivered_proto'] = _summarize_metric_list(delivered_proto_list)
    if glob_cons_preds:
        pooled_y = np.concatenate(private_labels)
        gp = cluster_scores(pooled_y, np.concatenate(glob_cons_preds), classes)
        out['global_private_consensus'] = dict(
            acc_pct=100.0 * float(gp['acc']),
            nmi=float(gp['nmi']),
            ari=float(gp['ari']),
        )
    return out


def train_case(method, seed, partition, cfg, models, inputs, assessment, edges, ledger,
               public_truth, anchor_weight=1.0, global_period=5, coverage_threshold=COVERAGE_THRESHOLD,
               public_distill_lr=None, public_ae_anchor=None, private_labels=None):
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    if public_distill_lr is None:
        public_distill_lr = PRIMARY_PUBLIC_DISTILL_LR if method == PRIMARY_METHOD else LEGACY_PUBLIC_DISTILL_LR
    if public_ae_anchor is None:
        public_ae_anchor = (method == PRIMARY_METHOD)
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(
        encoder=model_digest([c.model.encoder for c in clients]),
        head=model_digest([c.head for c in clients]),
        decoder=model_digest([c.decoder for c in clients]),
        pseudo=schedule_digest([c.pseudo.numpy() for c in clients]),
    )
    spec = SimpleNamespace(
        config=SimpleNamespace(samples=len(public), degree=1, public_edge_batch=cfg['relation_batch']),
        policy='fixed',
        steps=cfg['public_steps'],
    )
    fits = [None] * len(clients)
    last_consensus = None
    wire = ExtendedStatelessWire(ledger)
    extra_pairs = RoutedPairs(ledger)
    pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=public_distill_lr) for c in clients]
    mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]
    checkpoints = evaluation_rounds(cfg['rounds'])
    rows, evaluations, telemetry, center_choices = [], [], [], []

    def evaluate(rnd, membership_arrays=None):
        diag = (diagnose_public_teacher(membership_arrays, last_consensus, public_truth, edges, cfg['classes'])
                if membership_arrays is not None else None)
        decoupled = evaluate_decoupled(
            clients, private, public, assessment, fits, last_consensus,
            seed, anchor_weight, private_labels=private_labels,
        )
        evaluations.append(dict(
            round=rnd,
            clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
            decoupled=decoupled,
            traffic=ledger.snapshot(),
            public_diag=diag,
        ))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        ledger.begin(rnd)
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'],
                                        np.random.SeedSequence([seed, 1610, c.index, rnd])))
            if public_ae_anchor:
                for pids in batches(len(public), cfg['ae_batch_size'],
                                    np.random.SeedSequence([seed, 2610, c.index, rnd])):
                    c.reconstruction_optimizer.zero_grad(set_to_none=True)
                    hidden = F.relu(c.model.encoder.linear(public[pids]))
                    rec = F.mse_loss(torch.sigmoid(c.decoder(hidden)), public[pids])
                    rec.backward()
                    c.reconstruction_optimizer.step()

        local_refresh = (rnd - 1) % CENTER_PERIOD == 0
        global_refresh = (rnd - 1) % global_period == 0
        pre_observed_graphs = None

        if method == 'anchored_stateless':
            for c, x in zip(clients, private, strict=True):
                fits[c.index] = fit_private_clusters(c, x, None if local_refresh else fits[c.index])
        else:
            if global_refresh or last_consensus is None:
                if method in KNN_METHODS:
                    # Reuse the exact PairGraph kind=8 upload already required this round.
                    pre_observed_graphs = [
                        extra_pairs.observe(c, public, rnd, bool(i != ledger.leader))[0]
                        for i, c in enumerate(clients)
                    ]
                    if method in V2_METHODS:
                        consensus_graph = loo_mutual_knn_consensus_graph(pre_observed_graphs)
                    else:
                        consensus_graph = knn_consensus_graph(extra_pairs, pre_observed_graphs)
                else:
                    geoms = []
                    for i, c in enumerate(clients):
                        triu = encode_full_cosine_triu(c, public)
                        if i != ledger.leader:
                            triu, _ = wire(triu, rnd, i, 12)
                        geoms.append(decode_full_cosine_geometry(triu, len(public)))
                    consensus_graph = np.mean(geoms, axis=0)
                    consensus_graph = 0.5 * (consensus_graph + consensus_graph.T)
                    np.fill_diagonal(consensus_graph, 0.0)

                raw_consensus = spectral_partition(
                    consensus_graph, cfg['classes'], seed, row_norm=(method in V2_METHODS),
                    equal_capacity=(method != PRIMARY_METHOD),
                ).reshape(1, -1)
                received_consensus = []
                for i in range(len(clients)):
                    if i != ledger.leader:
                        msg, _ = wire(raw_consensus, rnd, i, 11)
                    else:
                        msg = raw_consensus.copy()
                    received_consensus.append(msg.ravel())
                last_consensus = received_consensus[0]
            else:
                received_consensus = [last_consensus] * len(clients)

            if local_refresh or fits[0] is None:
                for c, x, y_pub in zip(clients, private, received_consensus, strict=True):
                    if method in ADAPTIVE_METHODS:
                        distance = client_coverage_distance(c, x, public, y_pub)
                        use_consensus = distance >= coverage_threshold
                        center_choices.append(dict(
                            round=rnd, client=c.index, coverage_tv=distance,
                            center_source='consensus' if use_consensus else 'private',
                        ))
                        if not use_consensus:
                            fits[c.index] = fit_private_clusters(c, x, None)
                            continue
                    fits[c.index] = fit_consensus_anchored_clusters(
                        c, x, public, y_pub, anchor_weight=anchor_weight, em_steps=5,
                    )

        queries, candidates = dense.graph(seed, rnd, len(public), 112)
        teacher_scores, membership_arrays, public_graphs = [], [], []
        for i, c in enumerate(clients):
            cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
            if i != ledger.leader:
                cosine, _ = wire(cosine, rnd, i, 1)
                membership, _ = wire(membership, rnd, i, 2)
            membership_arrays.append(membership)
            cos_f = cosine.astype(np.float64) / 127.5 - 1.0
            mem_f = membership.astype(np.float64)
            tot = mem_f.sum(axis=1, keepdims=True)
            mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
            co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
            teacher_scores.append((np.exp((cos_f - 1.0) / TEMPERATURE), np.exp((co_f - 1.0) / TEMPERATURE)))
            if pre_observed_graphs is not None:
                graph = pre_observed_graphs[i]
            else:
                graph, _ = extra_pairs.observe(c, public, rnd, bool(i != ledger.leader))
            public_graphs.append(graph)

        edge_target_u8 = derive_fixed_edge_target_uint8(membership_arrays, edges)
        targets, teachers, pair_teachers = [], [], []
        for i in range(len(clients)):
            if i != ledger.leader:
                edge_recv, _ = wire(edge_target_u8, rnd, i, 10)
            else:
                edge_recv = edge_target_u8.copy()
            targets.append(edge_recv.ravel().astype(np.float64) / 255.0)

            sel = [v for j, v in enumerate(teacher_scores) if j != i]
            a = np.mean([v[0] for v in sel], axis=0)
            b = np.mean([v[1] for v in sel], axis=0)
            chosen = 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)

            graphs = [v for j, v in enumerate(public_graphs) if j != i]
            pairs, _ = extra_pairs.choose(
                graphs, queries, candidates, rnd, i, bool(i != ledger.leader), own_graph=public_graphs[i],
            )
            pair_teachers.append(pairs)

            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255.0).astype(np.uint8)
            if i != ledger.leader:
                code, _ = wire(code, rnd, i, 3)
            decoded = code.astype(np.float64)
            dist = decoded / decoded.sum(axis=1, keepdims=True)
            teachers.append(torch.tensor(dist, dtype=torch.float32))

        orders = []
        for c, values, teacher in zip(clients, targets, teachers, strict=True):
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
            opt = pub_adam[c.index]
            q_splits = np.array_split(np.arange(len(queries)), 4)
            for step in range(4):
                qrows = q_splits[step]
                ids = order.reshape(-1, cfg['relation_batch'])[step % cfg['public_steps']]
                vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                left, right = inverse.reshape(-1, 2).T
                opt.zero_grad(set_to_none=True)
                features = c.model.encode(public[vertices])
                similarity = (features[left] * features[right]).sum(dim=1)
                target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                pairs = pair_teachers[c.index][qrows]
                all_ids = np.unique(np.concatenate([queries[qrows], candidates[qrows].ravel(), pairs.ravel()]))
                z = c.model.encode(public[all_ids])
                qindex = np.searchsorted(all_ids, queries[qrows])
                cindex = np.searchsorted(all_ids, candidates[qrows])
                with torch.no_grad():
                    for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                        p_m.mul_(0.99).add_(p_s, alpha=0.01)
                    z_k = mom_enc[c.index](public[all_ids])
                logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                positive, negative = np.searchsorted(all_ids, pairs).T
                gap = (z[qindex] * (z_k[negative] - z_k[positive])).sum(dim=1)
                loss = loss + extra_pairs.weight * F.relu(extra_pairs.margin + gap).mean()
                loss.backward()
                opt.step()

        if ledger.snapshot()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {ledger.snapshot()['total_bytes']}")
        rows.append(dict(round=rnd, schedule=schedule_digest(orders), traffic=ledger.snapshot()))
        if rnd in checkpoints:
            evaluate(rnd, membership_arrays)
            telemetry.append(dict(round=rnd, **evaluations[-1]['public_diag']))
        elif local_refresh:
            telemetry.append(dict(
                round=rnd,
                **diagnose_public_teacher(membership_arrays, last_consensus, public_truth, edges, cfg['classes']),
            ))
        if rnd == cfg['rounds'] or rnd % 25 == 0:
            print(f'{seed} {partition} {method} {rnd}/{cfg["rounds"]}', flush=True)

    return dict(
        case=dict(seed=seed, partition=partition, method=method),
        initial=initial,
        final_encoder=model_digest([c.model.encoder for c in clients]),
        rows=rows,
        evaluations=evaluations,
        telemetry=telemetry,
        center_choices=center_choices,
        traffic=ledger.snapshot(),
    )


def worker(task):
    (seed, partition, method, data_dir, out, rounds, period, anchor_weight,
     global_period, coverage_threshold, public_distill_lr, public_ae_anchor,
     smoke, manifest_sha, resume) = task
    with threadpool_limits(1):
        cfg = dict(cold_config(seed, smoke), public_encoder_lr=.1, rounds=rounds, max_bytes=120_000_000)
        dataset = load_images(data_dir, False, smoke)
        if partition == 'long_tail':
            from experiments.public_consensus_kmeans.unknown_k_baseline import prepare_case
            models, inputs, assessment, provenance = prepare_case(dataset, cfg, partition)
        else:
            models, inputs, assessment, provenance = prepare(cfg, partition, dataset)
        public_truth = dataset[1][provenance['ids']['public']].numpy()
        private_labels = [dataset[1][pids].numpy() for pids in provenance['ids']['private']]
        path = out / 'runs' / f'{seed}_{partition}_{method}.json'
        receipt = path.with_suffix('.sha256.json')
        if resume and path.exists() and receipt.exists():
            if read(receipt)['sha256'] != sha(path):
                raise ValueError('Run checksum mismatch')
            run = read(path)
            if run['manifest_sha256'] != manifest_sha or run['provenance'] != provenance:
                raise ValueError('Run provenance mismatch')
            return run
        edges = make_matching(cfg['public_size'], seed)
        ledger = Ledger(period, True)
        started = time.perf_counter()
        run = train_case(
            method, seed, partition, cfg, models, inputs, assessment, edges, ledger,
            public_truth, anchor_weight=anchor_weight, global_period=global_period,
            coverage_threshold=coverage_threshold, public_distill_lr=public_distill_lr,
            public_ae_anchor=public_ae_anchor, private_labels=private_labels,
        )
        bound = None
        if method == 'anchored_stateless':
            bound = stateless_baseline_upper_bound(rounds, period)
        elif method in KNN_METHODS:
            bound = knn_consensus_upper_bound(rounds, period, global_period, cfg['public_size'])
        if bound is not None:
            if ledger.snapshot()['total_bytes'] > bound:
                raise ValueError(f'Communication bound violated: {ledger.snapshot()["total_bytes"]} > {bound}')
        nodes = ledger.node_rows()
        final = [n for n in nodes if n['round'] == rounds]
        run.update(
            config=cfg,
            method=method,
            seed=seed,
            partition=partition,
            provenance=provenance,
            manifest_sha256=manifest_sha,
            node_traffic=nodes,
            network_events=ledger.events,
            switches=ledger.switches,
            seconds=time.perf_counter() - started,
            final_encoder_sha256=run.pop('final_encoder'),
            communication_upper_bound_bytes=bound,
            peak_node_cumulative_bytes=max(n['cumulative_total_bytes'] for n in final),
            peak_node_round_bytes=max(n['peak_round_total_bytes'] for n in final),
            consensus_up_bytes=sum(e['bytes'] for e in ledger.events if e['kind'] == 'consensus_up'),
            consensus_down_bytes=sum(e['bytes'] for e in ledger.events if e['kind'] == 'consensus_down'),
        )
        write(path, run)
        write(receipt, dict(sha256=sha(path)))
        return run


def save_reports(out, runs):
    curves, summary, paired, per_client, diag_rows, choices = [], [], [], [], [], []
    by_context = {}

    for run in runs:
        ctx = dict(seed=run['seed'], partition=run['partition'], method=run['method'])
        by_context.setdefault((run['seed'], run['partition']), {})[run['method']] = run
        choices.extend(dict(**ctx, **row) for row in run.get('center_choices', []))
        for row in run['telemetry']:
            diag_rows.append(dict(**ctx, **row))
        for ev in run['evaluations']:
            enc = [c['encoder'] for c in ev['clients']]
            nt = [n for n in run['node_traffic'] if n['round'] == ev['round']]
            diag = ev['public_diag'] or {}
            dec = ev.get('decoupled') or {}
            rt = dec.get('repr_test') or {}
            pp = dec.get('priv_pub_kmeans') or {}
            pr = dec.get('delivered_proto') or {}
            gp = dec.get('global_private_consensus') or {}
            curves.append(dict(
                **ctx,
                round=ev['round'],
                bytes=ev['traffic']['total_bytes'],
                up_bytes=ev['traffic']['up_bytes'],
                down_bytes=ev['traffic']['down_bytes'],
                peak_node_cumulative_bytes=max(n['cumulative_total_bytes'] for n in nt),
                peak_node_round_bytes=max(n['peak_round_total_bytes'] for n in nt),
                encoder_acc_pct=100.0 * float(np.mean([c['acc'] for c in enc])),
                worst_acc_pct=100.0 * min(c['acc'] for c in enc),
                nmi=float(np.mean([c['nmi'] for c in enc])),
                ari=float(np.mean([c['ari'] for c in enc])),
                repr_test_acc_pct=rt.get('acc_pct'),
                repr_test_worst_acc_pct=rt.get('worst_acc_pct'),
                repr_test_nmi=rt.get('nmi'),
                repr_test_ari=rt.get('ari'),
                priv_pub_acc_pct=pp.get('acc_pct'),
                priv_pub_worst_acc_pct=pp.get('worst_acc_pct'),
                delivered_proto_acc_pct=pr.get('acc_pct'),
                delivered_proto_worst_acc_pct=pr.get('worst_acc_pct'),
                global_private_acc_pct=gp.get('acc_pct'),
                public_co_top_prec=diag.get('public_co_top_prec'),
                public_co_gap=diag.get('public_co_gap'),
                cross_client_slot_agree=diag.get('cross_client_slot_agree'),
                consensus_pub_acc=diag.get('consensus_pub_acc'),
                consensus_pub_ari=diag.get('consensus_pub_ari'),
            ))
            for c in ev['clients']:
                per_client.append(dict(
                    **ctx,
                    round=ev['round'],
                    client=c['client'],
                    acc_pct=100.0 * c['encoder']['acc'],
                    nmi=c['encoder']['nmi'],
                    ari=c['encoder']['ari'],
                    native_acc_pct=100.0 * c['native']['acc'],
                ))
        last = curves[-1]
        summary.append(dict(
            **ctx,
            round=last['round'],
            acc_pct=last['encoder_acc_pct'],
            worst_acc_pct=last['worst_acc_pct'],
            nmi=last['nmi'],
            ari=last['ari'],
            repr_test_acc_pct=last['repr_test_acc_pct'],
            repr_test_worst_acc_pct=last['repr_test_worst_acc_pct'],
            repr_test_nmi=last['repr_test_nmi'],
            repr_test_ari=last['repr_test_ari'],
            priv_pub_acc_pct=last['priv_pub_acc_pct'],
            priv_pub_worst_acc_pct=last['priv_pub_worst_acc_pct'],
            delivered_proto_acc_pct=last['delivered_proto_acc_pct'],
            delivered_proto_worst_acc_pct=last['delivered_proto_worst_acc_pct'],
            global_private_acc_pct=last['global_private_acc_pct'],
            bytes=last['bytes'],
            consensus_up_bytes=run['consensus_up_bytes'],
            consensus_down_bytes=run['consensus_down_bytes'],
            peak_node_cumulative_bytes=run['peak_node_cumulative_bytes'],
            peak_node_round_bytes=run['peak_node_round_bytes'],
            public_co_top_prec=last['public_co_top_prec'],
            public_co_gap=last['public_co_gap'],
            cross_client_slot_agree=last['cross_client_slot_agree'],
            consensus_pub_ari=last['consensus_pub_ari'],
            seconds=run['seconds'],
        ))

    for (seed, partition), group in sorted(by_context.items()):
        base = group.get('anchored_stateless')
        if base is None:
            continue
        base_last = base['evaluations'][-1]
        base_enc = [c['encoder'] for c in base_last['clients']]
        base_acc = 100.0 * float(np.mean([c['acc'] for c in base_enc]))
        base_worst = 100.0 * min(c['acc'] for c in base_enc)
        base_nmi = float(np.mean([c['nmi'] for c in base_enc]))
        base_ari = float(np.mean([c['ari'] for c in base_enc]))
        base_bytes = base['traffic']['total_bytes']
        for method, run in sorted(group.items()):
            if run['provenance']['inputs_sha256'] != base['provenance']['inputs_sha256']:
                raise ValueError('Paired inputs mismatch')
            if run['initial'] != base['initial']:
                raise ValueError('Paired initial state mismatch')
            if [r['schedule'] for r in run['rows']] != [r['schedule'] for r in base['rows']]:
                raise ValueError('Paired student schedule mismatch')
            if method == 'anchored_stateless':
                continue
            last = run['evaluations'][-1]
            enc = [c['encoder'] for c in last['clients']]
            acc = 100.0 * float(np.mean([c['acc'] for c in enc]))
            worst = 100.0 * min(c['acc'] for c in enc)
            nmi = float(np.mean([c['nmi'] for c in enc]))
            ari = float(np.mean([c['ari'] for c in enc]))
            total_b = run['traffic']['total_bytes']
            paired.append(dict(
                seed=seed,
                partition=partition,
                method=method,
                round=last['round'],
                method_acc_pct=acc,
                baseline_acc_pct=base_acc,
                acc_delta_pp=acc - base_acc,
                method_worst_pct=worst,
                baseline_worst_pct=base_worst,
                worst_delta_pp=worst - base_worst,
                nmi_delta=nmi - base_nmi,
                ari_delta=ari - base_ari,
                extra_bytes=total_b - base_bytes,
                extra_bytes_pct=100.0 * (total_b - base_bytes) / base_bytes,
                co_prec_delta=(last['public_diag']['public_co_top_prec'] - base_last['public_diag']['public_co_top_prec']),
            ))

    aggregate = []
    for partition, method in sorted({(r['partition'], r['method']) for r in summary}):
        same = [r for r in summary if r['partition'] == partition and r['method'] == method]
        co_precs = [r['public_co_top_prec'] for r in same if r['public_co_top_prec'] is not None]
        slot_agrees = [r['cross_client_slot_agree'] for r in same if r['cross_client_slot_agree'] is not None]
        pub_aris = [r['consensus_pub_ari'] for r in same if r['consensus_pub_ari'] is not None]
        def _opt_mean(key):
            vals = [r[key] for r in same if r.get(key) is not None]
            return float(np.mean(vals)) if vals else None
        aggregate.append(dict(
            partition=partition,
            method=method,
            cases=len(same),
            mean_acc_pct=float(np.mean([r['acc_pct'] for r in same])),
            mean_worst_acc_pct=float(np.mean([r['worst_acc_pct'] for r in same])),
            mean_nmi=float(np.mean([r['nmi'] for r in same])),
            mean_ari=float(np.mean([r['ari'] for r in same])),
            mean_repr_test_acc_pct=_opt_mean('repr_test_acc_pct'),
            mean_repr_test_worst_acc_pct=_opt_mean('repr_test_worst_acc_pct'),
            mean_repr_test_nmi=_opt_mean('repr_test_nmi'),
            mean_repr_test_ari=_opt_mean('repr_test_ari'),
            mean_priv_pub_acc_pct=_opt_mean('priv_pub_acc_pct'),
            mean_priv_pub_worst_acc_pct=_opt_mean('priv_pub_worst_acc_pct'),
            mean_delivered_proto_acc_pct=_opt_mean('delivered_proto_acc_pct'),
            mean_delivered_proto_worst_acc_pct=_opt_mean('delivered_proto_worst_acc_pct'),
            mean_global_private_acc_pct=_opt_mean('global_private_acc_pct'),
            mean_bytes=float(np.mean([r['bytes'] for r in same])),
            mean_consensus_up_bytes=float(np.mean([r['consensus_up_bytes'] for r in same])),
            mean_consensus_down_bytes=float(np.mean([r['consensus_down_bytes'] for r in same])),
            mean_co_top_prec=float(np.mean(co_precs)) if co_precs else None,
            mean_slot_agree=float(np.mean(slot_agrees)) if slot_agrees else None,
            mean_consensus_pub_ari=float(np.mean(pub_aris)) if pub_aris else None,
            mean_seconds=float(np.mean([r['seconds'] for r in same])),
        ))

    files = [
        ('curves.csv', curves),
        ('clients.csv', per_client),
        ('telemetry.csv', diag_rows),
        ('summary.csv', summary),
        ('aggregate_summary.csv', aggregate),
    ]
    if choices:
        files.append(('center_choices.csv', choices))
    if paired:
        files.append(('paired_vs_baseline.csv', paired))
    for name, rows in files:
        save_csv(out / name, rows, list(rows[0]))
    write(out / 'completed.json', dict(
        runs={str(Path('runs') / f"{r['seed']}_{r['partition']}_{r['method']}.json"): sha(out / 'runs' / f"{r['seed']}_{r['partition']}_{r['method']}.json") for r in runs},
        reports={name: sha(out / name) for name, _ in files},
    ))
    print('Completed consensus-anchored study:', out, flush=True)
    for row in aggregate:
        rt_s = f"{row['mean_repr_test_acc_pct']:.2f}%" if row['mean_repr_test_acc_pct'] is not None else 'n/a'
        pr_s = f"{row['mean_delivered_proto_acc_pct']:.2f}%" if row['mean_delivered_proto_acc_pct'] is not None else 'n/a'
        print(
            f"  {row['partition']:13s} {row['method']:34s} "
            f"repr_test={rt_s} proto={pr_s} legacy={row['mean_acc_pct']:.2f}% "
            f"bytes={row['mean_bytes']:.0f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, default=RESULTS_DIR / 'mnist_50_consensus')
    p.add_argument('--rounds', type=int, default=50)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--rotation-period', type=int, default=10)
    p.add_argument('--global-period', type=int, default=5)
    p.add_argument('--anchor-weight', type=float,
                   help='Public sample weight. Defaults to 0.25 for adaptive KNN and 1.0 for the fixed controls.')
    p.add_argument('--coverage-threshold', type=float, default=COVERAGE_THRESHOLD)
    p.add_argument('--public-distill-lr', type=float,
                   help='Public distillation Adam lr. Defaults to 1e-4 for primary v2_nearest and 1e-3 for legacy controls.')
    p.add_argument('--public-ae-anchor', action=argparse.BooleanOptionalAction, default=None,
                   help='Enable/disable zero-communication local public-pool AE reconstruction. Defaults to enabled for primary v2_nearest.')
    p.add_argument('--seeds', default='1501,1502')
    p.add_argument('--partitions', default='iid,dirichlet_0.1')
    p.add_argument('--methods', default=PRIMARY_METHOD)
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    if min(a.rounds, a.jobs, a.rotation_period, a.global_period) < 1:
        p.error('Invalid numeric options')
    if a.anchor_weight is not None and not (np.isfinite(a.anchor_weight) and a.anchor_weight > 0):
        p.error('--anchor-weight must be positive and finite')
    if a.public_distill_lr is not None and not (np.isfinite(a.public_distill_lr) and a.public_distill_lr > 0):
        p.error('--public-distill-lr must be positive and finite')
    if not 0 <= a.coverage_threshold <= 1:
        p.error('--coverage-threshold must be between 0 and 1')
    if a.synthetic and a.rounds > 10:
        p.error('Synthetic smoke is limited to 10 rounds')
    seeds = [int(s) for s in a.seeds.split(',')]
    parts = a.partitions.split(',')
    methods = tuple(a.methods.split(','))
    if any(x not in ('iid', 'dirichlet_0.1', 'long_tail') for x in parts) or any(m not in METHODS for m in methods):
        p.error('Unsupported partition or method')
    if a.synthetic and 'long_tail' in parts:
        p.error('The long-tail public pool requires real MNIST')
    if len(set(seeds)) != len(seeds) or len(set(parts)) != len(parts) or len(set(methods)) != len(methods):
        p.error('Duplicate seeds, partitions, or methods')

    anchor_weights = {
        method: a.anchor_weight if a.anchor_weight is not None
        else (ADAPTIVE_ANCHOR_WEIGHT if method in ADAPTIVE_METHODS else 1.0)
        for method in methods
    }
    public_distill_lrs = {
        method: a.public_distill_lr if a.public_distill_lr is not None
        else (PRIMARY_PUBLIC_DISTILL_LR if method == PRIMARY_METHOD else LEGACY_PUBLIC_DISTILL_LR)
        for method in methods
    }
    public_ae_anchors = {
        method: a.public_ae_anchor if a.public_ae_anchor is not None
        else (method == PRIMARY_METHOD)
        for method in methods
    }
    out, data_dir = a.output.resolve(), a.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out):
        p.error('Data/output overlap')
    if not a.synthetic and not (data_dir / 'MNIST/raw').is_dir():
        p.error(f'MNIST/raw not found under {data_dir}')

    sources = source_fingerprints()
    if 'long_tail' in parts:
        setup_path = 'experiments/public_consensus_kmeans/unknown_k_baseline.py'
        sources[setup_path] = sha(ROOT_DIR / setup_path)
    manifest = dict(
        rounds=a.rounds,
        seeds=seeds,
        partitions=parts,
        methods=list(methods),
        rotation_period=a.rotation_period,
        center_period=CENTER_PERIOD,
        global_period=a.global_period,
        anchor_weights=anchor_weights,
        coverage_threshold=a.coverage_threshold,
        public_distill_lrs=public_distill_lrs,
        public_ae_anchors=public_ae_anchors,
        synthetic=a.synthetic,
        data_dir=None if a.synthetic else str(data_dir),
        sources=sources,
        versions=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__),
    )
    marker = out / 'manifest.json'
    if marker.exists():
        if not a.resume or read(marker) != json.loads(json.dumps(manifest)):
            p.error('Resume requires exact manifest match')
    else:
        if out.exists() and any(out.iterdir()):
            p.error('Fresh empty output required')
        write(marker, manifest)

    tasks = [
        (s, part, m, data_dir, out, a.rounds, a.rotation_period, anchor_weights[m],
         a.global_period, a.coverage_threshold, public_distill_lrs[m], public_ae_anchors[m],
         a.synthetic, sha(marker), a.resume)
        for s, part, m in itertools.product(seeds, parts, methods)
    ]
    if a.jobs == 1 or len(tasks) == 1:
        configure_threads()
        runs = [worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(a.jobs, len(tasks)), initializer=configure_threads) as pool:
            runs = list(pool.map(worker, tasks))
    save_reports(out, runs)


if __name__ == '__main__':
    main()
