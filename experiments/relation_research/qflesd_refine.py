"""Controlled short-run refinement of FLESD-inspired dual-channel distillation (< 120 MB).

Tests whether removing collapsed-client domination in the peer ensemble fixes non-IID
negative transfer while keeping the exact baseline wire budget (~94.4 MB / 300 rounds).

Arms:
  softw_self     : pure 0-byte local control (own 4-bit codes + own cos/co teacher, Adam 1e-3, EMA 0.99, 4 steps)
  softw_peers    : peer cos/co softmax weighted by unsupervised peer cosine std (0 extra bytes), 4 steps
  softw_2s_self  : pure 0-byte local control, 2 steps/round (128 queries/step, same step count as baseline)
  softw_2s_peers : peer softw, 2 steps/round
  mix_2s_peers   : 0.5 * own_dist + 0.5 * peer_softw_dist, 2 steps/round (same self control: softw_2s_self)
  mix_4s_peers   : 0.5 * own_dist + 0.5 * peer_softw_dist, 4 steps/round (same self control: softw_self)
"""
import argparse
import copy
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import sha, write
from experiments.mnist_cold_start.run import config as cold_config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import ROOT, save_csv
from experiments.mnist_soft_teacher.run import configure_threads, soft_codes
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

TEMPERATURE = 0.1


def train_arm(arm, seed, partition, cfg, models, inputs, assessment, edges):
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))

    is_self = arm.endswith('_self')
    is_shuffled = arm.endswith('_shuffled')
    is_mix = arm.startswith('mix_')
    n_steps = 2 if '_2s_' in arm else 4
    communicates = not is_self

    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4) if communicates else None
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

    pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=0.001) for c in clients]
    mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]

    def traffic():
        base = traffic_snapshot(protocol)
        return dict(up_bytes=base['up_bytes'] + up, down_bytes=base['down_bytes'] + down,
                    total_bytes=base['total_bytes'] + up + down, dense_up_bytes=up, dense_down_bytes=down)

    def evaluate(rnd):
        evaluations.append(dict(round=rnd,
                                clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
                                traffic=traffic()))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'],
                                        np.random.SeedSequence([seed, 1610, c.index, rnd])))

        codes = []
        for c, x in zip(clients, private, strict=True):
            fits[c.index], code = soft_codes(c, x, public, edges,
                                             None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
            codes.append(code)
        if protocol is not None:
            protocol.exchange(codes)
            targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
        else:
            targets = [x.astype(np.float64) / 15.0 for x in codes]

        queries, candidates = dense.graph(seed, rnd, len(public))
        per_client_dist = []
        per_client_std = []
        for i, c in enumerate(clients):
            cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
            if i and communicates:
                cosine, n = dense.serialize_array(cosine, rnd, i, 1)
                membership, m = dense.serialize_array(membership, rnd, i, 2)
                up += n + m
            cos_f = cosine.astype(np.float64) / 127.5 - 1.0
            per_client_std.append(max(float(cos_f.std()), 1e-6))
            per_client_dist.append(dense.teacher_from_wire(cosine, membership, queries, candidates))

        teachers = []
        for i in range(len(clients)):
            if is_self:
                chosen = per_client_dist[i]
            else:
                peer_ids = [j for j in range(len(clients)) if j != i]
                w = np.asarray([per_client_std[j] for j in peer_ids], dtype=np.float64)
                w /= w.sum()
                peer_dist = sum(wj * per_client_dist[j] for wj, j in zip(w, peer_ids, strict=True))
                chosen = 0.5 * per_client_dist[i] + 0.5 * peer_dist if is_mix else peer_dist
            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255.0).astype(np.uint8)
            if i and communicates:
                code, n = dense.serialize_array(code, rnd, i, 3)
                down += n
            decoded = code.astype(np.float64)
            dist = decoded / decoded.sum(axis=1, keepdims=True)
            if is_shuffled:
                rng_s = np.random.default_rng(np.random.SeedSequence([seed, 8801, rnd, i]))
                dist = dist[rng_s.permutation(len(dist))]
                targets[i] = targets[i][rng_s.permutation(len(targets[i]))]
            teachers.append(torch.tensor(dist, dtype=torch.float32))

        orders = []
        q_splits = np.array_split(np.arange(len(queries)), n_steps)
        for c, values, teacher in zip(clients, targets, teachers, strict=True):
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
            opt = pub_adam[c.index]
            for step in range(n_steps):
                qrows = q_splits[step]
                ids = order.reshape(-1, cfg['relation_batch'])[step % cfg['public_steps']]
                vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                left, right = inverse.reshape(-1, 2).T
                opt.zero_grad(set_to_none=True)
                features = c.model.encode(public[vertices])
                similarity = (features[left] * features[right]).sum(dim=1)
                target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                z = c.model.encode(public[all_ids])
                qindex = np.searchsorted(all_ids, queries[qrows])
                cindex = np.searchsorted(all_ids, candidates[qrows])
                with torch.no_grad():
                    for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                        p_m.mul_(0.99).add_(p_s, alpha=0.01)
                    z_k = mom_enc[c.index](public[all_ids])
                logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                loss.backward()
                opt.step()

        if traffic()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {traffic()['total_bytes']}")
        rows.append(dict(round=rnd, schedule=schedule_digest(orders), traffic=traffic()))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {partition} {arm} {rnd}/{cfg['rounds']}", flush=True)
    return dict(case=dict(seed=seed, partition=partition, arm=arm), initial=initial,
                rows=rows, evaluations=evaluations, traffic=traffic())


def run_case(args):
    seed, partition, data_dir, out, rounds, arms, manifest_hash = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, False)
        cfg = dict(cold_config(seed, False), public_encoder_lr=.1, rounds=rounds, max_bytes=120_000_000)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        rows, receipts = [], {}
        ref_init = None
        for arm in arms:
            run = train_arm(arm, seed, partition, cfg, models, inputs, assessment, edges)
            if ref_init is None:
                ref_init = run['initial']
            elif run['initial'] != ref_init:
                raise ValueError('Initial state mismatch')
            run.update(provenance=provenance, manifest_sha256=manifest_hash)
            path = out / 'runs' / f'{seed}_{partition}_{arm}.json'
            write(path, run)
            receipts[path.name] = sha(path)
            for point in run['evaluations']:
                row = dict(seed=seed, partition=partition, arm=arm, round=point['round'],
                           bytes=point['traffic']['total_bytes'])
                for metric in ('encoder', 'native'):
                    for measure in ('acc', 'nmi', 'ari', 'largest'):
                        row[f'{metric}_{measure}'] = float(np.mean([c[metric][measure] for c in point['clients']]))
                    row[f'{metric}_worst'] = min(c[metric]['acc'] for c in point['clients'])
                rows.append(row)
        return rows, receipts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='iid,dirichlet_0.1')
    parser.add_argument('--arms', default='softw_self,softw_peers,softw_2s_self,softw_2s_peers,mix_2s_peers,mix_4s_peers')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.jobs < 1:
        parser.error('Short run requires 1..100 rounds')
    arms = args.arms.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]
    parts = args.partitions.split(',')
    out, data_dir = args.output.resolve(), args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out) or (out.exists() and any(out.iterdir())):
        parser.error('Use a new empty output separate from data')
    manifest = dict(options=vars(args) | dict(output=str(out), data_dir=str(data_dir)),
                    source_sha256=sha(Path(__file__)))
    write(out / 'manifest.json', manifest)
    cases = [(s, p, data_dir, out, args.rounds, arms, sha(out / 'manifest.json'))
             for s, p in itertools.product(seeds, parts)]
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)), initializer=configure_threads) as pool:
        results = list(pool.map(run_case, cases))
    rows, receipts = [], {}
    for rr, hh in results:
        rows.extend(rr); receipts.update(hh)
    save_csv(out / 'curves.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=sha(out / 'manifest.json'), runs=receipts,
                                       report_sha256=sha(out / 'curves.csv')))
    print('Completed qflesd refinement:', out, flush=True)


if __name__ == '__main__':
    main()
