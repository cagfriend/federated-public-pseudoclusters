"""Paired private reconstruction and public relation updates."""

import copy
import time
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F

from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.evaluate import scores
from experiments.mnist_cold_start.engine import shuffled_targets
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import hard_relations
from experiments.public_scaling.head import Head
from experiments.public_scaling.protocol import RelationProtocol


LOCAL = 'local'
AGGREGATE = 'aggregate'
SHUFFLED = 'shuffled'
ORACLE = 'oracle'
METHODS = (LOCAL, AGGREGATE, SHUFFLED, ORACLE)
TRAFFIC_KEYS = ('up_bytes', 'down_bytes', 'total_bytes', 'messages')


def fit_clusters(features, cfg, client):
    return KMeans(n_clusters=cfg['classes'], n_init=3, max_iter=100,
                  random_state=cfg['seed'] + 101 * client).fit(features)


class Client:
    def __init__(self, model, private, cfg, index):
        self.model = copy.deepcopy(model)
        self.index = index
        self.cfg = cfg
        width = model.encoder.width
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg['seed'] + 1520 + index)
            self.decoder = nn.Linear(width, private.shape[1])
            self.head = nn.Linear(width, cfg['classes'])
        initial = Head(width, cfg['classes'], cfg['seed'], index)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(initial.w))
            self.head.bias.copy_(torch.from_numpy(initial.b))
            initial_features = self.model.encode(private).double().numpy()
        self.pseudo = torch.from_numpy(fit_clusters(initial_features, cfg, index).labels_.astype(np.int64))
        self.reconstruction_optimizer = torch.optim.Adam(
            list(self.model.encoder.parameters()) + list(self.decoder.parameters()), lr=cfg['ae_lr'])
        self.head_optimizer = torch.optim.SGD(self.head.parameters(), lr=cfg['head_lr'])
        weight = cfg['public_weights'][index]
        self.public_optimizer = torch.optim.SGD([
            {'params': self.model.encoder.parameters(), 'lr': cfg['public_encoder_lr'] * weight},
            {'params': self.head.parameters(), 'lr': cfg['head_lr'] * weight},
        ])

    def update_private(self, private, order):
        reconstruction_sum = head_sum = 0.
        for ids in order:
            inputs = private[ids]
            self.reconstruction_optimizer.zero_grad(set_to_none=True)
            self.head_optimizer.zero_grad(set_to_none=True)
            hidden = F.relu(self.model.encoder.linear(inputs))
            reconstruction = F.mse_loss(torch.sigmoid(self.decoder(hidden)), inputs)
            # The native head uses a common unsupervised target. Only reconstruction
            # updates the private encoder, so head fitting cannot change the AE objective.
            logits = self.head(F.normalize(hidden.detach(), dim=1, eps=1e-12))
            head_loss = F.cross_entropy(logits, self.pseudo[ids])
            (reconstruction + head_loss).backward()
            self.reconstruction_optimizer.step()
            self.head_optimizer.step()
            reconstruction_sum += reconstruction.item() * len(ids)
            head_sum += head_loss.item() * len(ids)
        return reconstruction_sum / len(private), head_sum / len(private)

    @torch.no_grad()
    def teacher(self, public, edges):
        labels = self.head(self.model.encode(public)).argmax(dim=1).numpy()
        return hard_relations(labels, edges)

    def update_public(self, public, edges, targets, order):
        batch = self.cfg['relation_batch']
        loss_sum = 0.
        max_encoder_grad = 0.
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
            left, right = inverse.reshape(-1, 2).T
            self.public_optimizer.zero_grad(set_to_none=True)
            p = self.head(self.model.encode(public[vertices])).softmax(dim=1).double()
            agreement = (p[left] * p[right]).sum(dim=1).clamp(1e-12, 1. - 1e-12)
            loss = F.binary_cross_entropy(agreement, torch.from_numpy(targets[ids]))
            loss.backward()
            grad = self.model.encoder.linear.weight.grad
            if not torch.isfinite(loss) or grad is None or not torch.isfinite(grad).all():
                raise ValueError('Invalid public loss or encoder gradient')
            max_encoder_grad = max(max_encoder_grad, torch.linalg.vector_norm(grad).item())
            self.public_optimizer.step()
            loss_sum += loss.item() * len(ids)
        return loss_sum / len(order), max_encoder_grad

    @torch.no_grad()
    def evaluate(self, private, assessment):
        truth = assessment['truth'].numpy()
        features = self.model.encode(private).double().numpy()
        test = self.model.encode(assessment['test'])
        kmeans = fit_clusters(features, self.cfg, self.index).predict(test.double().numpy())
        native = self.head(test).argmax(dim=1).numpy()
        return dict(client=self.index, encoder=scores(truth, kmeans, self.cfg['classes']),
                    native=scores(truth, native, self.cfg['classes']))


def traffic_snapshot(protocol):
    values = protocol.traffic.snapshot() if protocol else {}
    return {key: values.get(key, 0) for key in TRAFFIC_KEYS}


def train(case, cfg, models, train_data, assessment, edges, checkpoints, *, replay=None, oracle=None):
    method = case['method']
    if (replay is not None) != (method == SHUFFLED) or (oracle is not None) != (method == ORACLE):
        raise ValueError('Unexpected target source for this branch')
    private, public = train_data['private'], train_data['public']
    seed = cfg['seed']
    setup_start = time.perf_counter()
    clients = [Client(m, x, cfg, idx) for idx, (m, x) in enumerate(zip(models, private, strict=True))]
    protocol = (RelationProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), adaptive=True)
                if method == AGGREGATE else None)
    setup_seconds = time.perf_counter() - setup_start
    setup_bytes = traffic_snapshot(protocol)
    previous_bytes = setup_bytes
    sampling = SimpleNamespace(samples=len(public), degree=1, public_edge_batch=cfg['relation_batch'])
    spec = SimpleNamespace(config=sampling, policy='fixed', steps=cfg['public_steps'])
    budget = cfg['public_steps'] * cfg['relation_batch']
    rows, evaluations = [], []

    def evaluate(rnd):
        evaluations.append(dict(round=rnd, traffic=traffic_snapshot(protocol),
                                clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)]))

    initial_encoder = model_digest([c.model.encoder for c in clients])
    initial_head = model_digest([c.head for c in clients])
    initial_decoder = model_digest([c.decoder for c in clients])
    pseudo = schedule_digest([c.pseudo.numpy() for c in clients])
    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        started = time.perf_counter()
        private_orders = [batches(len(x), cfg['ae_batch_size'],
                                  np.random.SeedSequence([seed, 1610, c.index, rnd]))
                          for c, x in zip(clients, private, strict=True)]
        private_losses = [c.update_private(x, order)
                          for c, x, order in zip(clients, private, private_orders, strict=True)]
        private_seconds = time.perf_counter() - started
        teacher_seconds = wire_seconds = public_seconds = 0.
        teacher_bits = counts = None
        orders, public_losses, public_grads = [], [], []
        changed = 0
        if protocol:
            t = time.perf_counter()
            teacher_bits = [c.teacher(public, edges) for c in clients]
            teacher_seconds = time.perf_counter() - t
            t = time.perf_counter()
            protocol.exchange(teacher_bits)
            wire_seconds = time.perf_counter() - t
            counts = np.sum(teacher_bits, axis=0)
            if any(not np.array_equal(counts, v) for v in protocol.client_counts):
                raise ValueError('Committed aggregate differs from full teacher recount')
        if method != LOCAL:
            t = time.perf_counter()
            for c in clients:
                order = selected_edges(spec, seed, c.index, rnd)
                if len(order) != budget or len(np.unique(order)) != budget:
                    raise ValueError('Unexpected public edge budget')
                orders.append(order)
                if method == AGGREGATE:
                    targets = protocol.client_counts[c.index].astype(np.float64) / len(clients)
                elif method == ORACLE:
                    targets = oracle
                else:
                    source = np.asarray(replay[rnd-1]['aggregate_counts'], dtype=np.float64) / len(clients)
                    targets = shuffled_targets(source, order, sampling, seed, c.index, rnd)
                    changed += int(np.count_nonzero(targets[order] != source[order]))
                loss, grad = c.update_public(public, edges, targets, order)
                public_losses.append(loss)
                public_grads.append(grad)
            public_seconds = time.perf_counter() - t
        current_bytes = traffic_snapshot(protocol)
        row_bytes = {key: current_bytes[key] - previous_bytes[key] for key in current_bytes}
        previous_bytes = current_bytes
        rows.append(dict(round=rnd, traffic=row_bytes, private_seconds=private_seconds,
                         teacher_seconds=teacher_seconds, wire_seconds=wire_seconds, public_seconds=public_seconds,
                         private_schedule_sha256=schedule_digest([np.concatenate(o) for o in private_orders]),
                         private_steps_per_client=[len(o) for o in private_orders],
                         public_schedule_sha256=schedule_digest(orders) if orders else None,
                         public_edges_per_client=[len(o) for o in orders],
                         reconstruction_loss=mean(x[0] for x in private_losses),
                         private_head_loss=mean(x[1] for x in private_losses),
                         public_loss=mean(public_losses) if public_losses else None,
                         public_encoder_grad_norm_max_by_client=public_grads,
                         shuffled_positions_changed=changed,
                         aggregate_counts=counts.tolist() if counts is not None else None,
                         teacher_bits=[np.packbits(bits, bitorder='little').tobytes().hex()
                                       for bits in teacher_bits] if teacher_bits is not None else None))
        if rnd in checkpoints:
            evaluate(rnd)
        if rnd % 50 == 0 or rnd == cfg['rounds']:
            print(f'{seed} {case["partition"]} {method}: {rnd}/{cfg["rounds"]}', flush=True)
    final = traffic_snapshot(protocol)
    if any(setup_bytes[k] + sum(row['traffic'][k] for row in rows) != final[k] for k in final):
        raise ValueError('Invalid cumulative traffic ledger')
    if setup_bytes['total_bytes'] != setup_bytes['up_bytes'] + setup_bytes['down_bytes'] or any(
            r['traffic']['total_bytes'] != r['traffic']['up_bytes'] + r['traffic']['down_bytes'] for r in rows):
        raise ValueError('Unbalanced uplink and downlink ledger')
    final_encoder = model_digest([c.model.encoder for c in clients])
    if final_encoder == initial_encoder or (method != LOCAL and
            any(not any(row['public_encoder_grad_norm_max_by_client'][k] > 0 for row in rows)
                for k in range(len(clients)))):
        raise ValueError('Encoder updates did not reach every expected training path')
    return dict(case=case, initial_encoder_sha256=initial_encoder, initial_head_sha256=initial_head,
                initial_decoder_sha256=initial_decoder, private_pseudo_sha256=pseudo,
                final_encoder_sha256=final_encoder, final_head_sha256=model_digest([c.head for c in clients]),
                setup_seconds=setup_seconds, setup_bytes=setup_bytes, traffic=final,
                rows=rows, evaluations=evaluations)
