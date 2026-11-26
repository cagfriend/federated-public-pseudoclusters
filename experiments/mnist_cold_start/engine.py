"""Reuse the MNIST D engine and alter only the ablation's training branches."""

import copy
import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.early_cluster_guard import engine as guard_engine
from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.evaluate import scores
from experiments.private_corrected_guard.engine import CorrectedGuardOurs
from experiments.public_budget.student import schedule_digest, selected_edges, update
from experiments.public_scaling.certification import hard_relations


AGGREGATE = 'D-aggregate'
SHUFFLED = 'D-shuffled'
PUBLIC_ONLY = 'D-public-only'
SELF = 'Self-only'
LOCAL = 'Local'
WIRE_METHODS = (AGGREGATE, SHUFFLED, PUBLIC_ONLY)


def warm_two_batches(cfg, models, private, batch_size):
    """Take two AE updates from copies of exactly the random-arm encoders."""
    models = copy.deepcopy(models)
    seed = cfg['seed']
    for client, (model, images) in enumerate(zip(models, private, strict=True)):
        model.encoder.requires_grad_(True)
        before = model_digest([model.encoder])
        torch.manual_seed(seed + 1520 + client)
        decoder = nn.Linear(model.encoder.width, images.shape[1])
        optimizer = torch.optim.Adam(list(model.encoder.parameters()) + list(decoder.parameters()), lr=cfg['ae_lr'])
        order = batches(len(images), batch_size, seed + 101 * client)
        if len(order) < 2:
            raise ValueError('Two AE batches are required on every client')
        for ids in order[:2]:
            inputs = images[ids]
            optimizer.zero_grad()
            prediction = torch.sigmoid(decoder(F.relu(model.encoder.linear(inputs))))
            F.mse_loss(prediction, inputs).backward()
            optimizer.step()
        if model_digest([model.encoder]) == before:
            raise ValueError('Two AE updates left the encoder unchanged')
    return models


def prepare_branches(cfg, models, train, test):
    template = CorrectedGuardOurs(copy.deepcopy(models), cfg, None, train['private'], train['public'],
                                  initialization='random', strength=.5, until=cfg['rounds'], all_clients=True)
    with torch.no_grad():
        features = [model.encode(test).double().numpy() for model in template.models]
    pseudo = hashlib.sha256()
    for labels in template.pseudo:
        pseudo.update(labels.astype('<u4').tobytes())
    return template, features, pseudo.hexdigest()


def native_scores(heads, test_features, truth, classes):
    return [dict(client=c, **scores(truth, (z @ h.w.T + h.b).argmax(1), classes))
            for c, (h, z) in enumerate(zip(heads, test_features, strict=True))]


def encoder_scores(centers, test_features, truth, classes):
    return [dict(client=c, **scores(truth, (2 * z @ u.T - (u*u).sum(axis=1)).argmax(1), classes))
            for c, (u, z) in enumerate(zip(centers, test_features, strict=True))]


def shuffled_targets(targets, order, cfg, seed, client, rnd):
    """Permute only the target values inside each student minibatch."""
    output = targets.copy()
    for block, offset in enumerate(range(0, len(order), cfg.public_edge_batch)):
        idx = order[offset:offset + cfg.public_edge_batch]
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1416, client, rnd, block]))
        output[idx] = targets[idx][rng.permutation(len(idx))]
        if not np.array_equal(np.sort(output[idx]), np.sort(targets[idx])):
            raise ValueError('The shuffled baseline changed a minibatch target distribution')
    return output


def skip_private(*args):
    return 0.0, 0, None


def train_branch(case, cfg, template, test_features, truth, public_inputs, eval_points):
    method = case['method']
    branch = copy.deepcopy(template)
    clients = len(branch.heads)
    has_private = method != PUBLIC_ONLY
    exchanges = method in WIRE_METHODS
    initial_encoder = model_digest(branch.models)
    initial_head = branch.state_digest()
    if not exchanges:
        branch.protocol = None
    if not has_private:
        branch.private = branch.pseudo = (None,) * clients
        branch.centers = branch.counts = branch.all_log_priors = None
        branch.private_update = skip_private

    def traffic():
        src = branch.traffic() if exchanges else {}
        return {field: src.get(field, 0) for field in ('total_bytes', 'up_bytes', 'down_bytes', 'messages')}

    points, rows, orders = [], [], []
    audited, changed = 0, 0

    def checked_student(head, features, edges, targets, spec, seed, client, rnd):
        nonlocal changed
        order = selected_edges(spec, seed, client, rnd)
        if method == SHUFFLED:
            permuted = shuffled_targets(targets, order, spec.config, seed, client, rnd)
            changed += int(np.count_nonzero(targets[order] != permuted[order]))
            targets = permuted
        loss, endpoints, used = update(head, features, edges, targets, spec, seed, client, rnd)
        expected = cfg['public_steps'] * cfg['relation_batch']
        if len(used) != expected or len(np.unique(used)) != expected or not np.array_equal(used, order):
            raise ValueError('Invalid paired student edge budget')
        orders.append(used)
        return loss, endpoints, used

    def evaluate(rnd):
        points.append(dict(round=rnd, clients=native_scores(branch.heads, test_features, truth, cfg['classes']),
                           traffic=traffic()))

    evaluate(0)
    setup = traffic()
    previous = setup
    seed = cfg['seed']
    with patch.object(guard_engine, 'update', checked_student):
        for rnd in range(1, cfg['rounds'] + 1):
            orders.clear()
            changed = 0
            teacher = None
            if exchanges:
                stats = branch.round(None, public_inputs, seed, rnd)
                audited += branch.audit()
                teacher = [float(bits.mean()) for bits in branch.last_relations]
                private_loss = stats['private_loss'] if has_private else None
                public_loss = stats['public_loss']
            else:
                branch.guard_stats = []
                losses = [branch.private_update(h, z, y, branch.config, seed, c, rnd)[0]
                          for c, (h, z, y) in enumerate(zip(branch.heads, branch.private, branch.pseudo, strict=True))]
                private_loss = float(np.mean(losses))
                public_loss = None
                if method == SELF:
                    bits = [hard_relations((z @ h.w.T + h.b).argmax(1), branch.edges)
                            for h, z in zip(branch.heads, branch.public, strict=True)]
                    teacher = [float(r.mean()) for r in bits]
                    losses = []
                    for c, (h, z, targets) in enumerate(zip(branch.heads, branch.public, bits, strict=True)):
                        conf = SimpleNamespace(**vars(branch.config))
                        conf.public_weight = cfg['public_weights'][c]
                        spec = SimpleNamespace(config=conf, policy='fixed', steps=cfg['public_steps'])
                        loss, _, _ = checked_student(h, z, branch.edges, targets, spec, seed, c, rnd)
                        losses.append(loss)
                    public_loss = float(np.mean(losses))

            if len(orders) != (0 if method == LOCAL else clients):
                raise ValueError('Missing or unexpected public student updates')
            if len(branch.guard_stats) != (clients if has_private else 0):
                raise ValueError('Missing or unexpected private updates')
            current = traffic()
            delta = {key: value - previous[key] for key, value in current.items()}
            previous = current
            if delta['total_bytes'] != delta['up_bytes'] + delta['down_bytes']:
                raise ValueError('Unbalanced traffic ledger')
            rows.append(dict(round=rnd, traffic=delta, private_loss=private_loss, public_loss=public_loss,
                             private_samples_per_client=[len(z) for z in branch.private] if has_private else [0]*clients,
                             public_edges_per_client=[len(order) for order in orders],
                             student_schedule_sha256=schedule_digest(orders) if orders else None,
                             teacher_positive_by_client=teacher, shuffled_values_changed=changed))
            if rnd in eval_points:
                evaluate(rnd)
            if rnd == cfg['rounds'] or rnd % 50 == 0:
                print(f'{case["seed"]} {case["partition"]} {case["start"]} {method}: {rnd}/{cfg["rounds"]}', flush=True)

    final = traffic()
    if any(setup[key] + sum(row['traffic'][key] for row in rows) != final[key] for key in final):
        raise ValueError('Cumulative traffic disagrees with the round ledger')
    if audited != (cfg['rounds'] * clients * len(branch.edges) if exchanges else 0):
        raise ValueError('Wrong number of audited teacher relations')
    if model_digest(branch.models) != initial_encoder:
        raise ValueError('A frozen encoder changed')
    return dict(case=case, initial_head_sha256=initial_head, initial_encoder_sha256=initial_encoder,
                final_head_sha256=branch.state_digest(), rows=rows, evaluations=points,
                traffic=final, relation_audits=audited)
