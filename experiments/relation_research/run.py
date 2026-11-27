"""FLESD-inspired ensemble-before-normalisation and stopped-key ablations.
Not a full reproduction of FLESD; preserve original message shapes and initial states.
"""
"""Paired dense public-relation distillation with a serialized traffic ledger."""

import argparse
import copy
import itertools
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import PARTITIONS, SEEDS, config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_soft_teacher.run import soft_codes, distances, accuracy, configure_threads
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

TEMPERATURE = 0.1


def graph(seed, rnd, count):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4823, rnd]))
    order = rng.permutation(count)
    half = count // 2
    queries, pool = order[:half], order[half:]
    width = min(112, half)
    offsets = rng.permutation(half)[:width]
    candidates = pool[(np.arange(half)[:, None] + offsets) % half]
    return queries, candidates


def distribution(values):
    values = values - values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=1, keepdims=True)


@torch.no_grad()
def encode_teacher(client, public, fit, queries, candidates):
    z = client.model.encode(public).cpu().numpy().astype(np.float64)
    cosine = np.sum(z[queries, None] * z[candidates], axis=2).clip(-1, 1)
    cosine_bytes = np.rint((cosine + 1) * 127.5).astype(np.uint8)
    centers, temperature = fit
    squared = distances(z, centers)
    membership = distribution(-squared / temperature)
    membership_bytes = np.rint(membership * 255).astype(np.uint8)
    return cosine_bytes, membership_bytes


def teacher_from_wire(cosine, membership, queries, candidates):
    cosine = cosine.astype(np.float64) / 127.5 - 1
    membership = membership.astype(np.float64)
    totals = membership.sum(axis=1, keepdims=True)
    membership = np.divide(membership, totals, out=np.full_like(membership, 1 / membership.shape[1]), where=totals != 0)
    co = np.sum(membership[queries, None] * membership[candidates], axis=2)
    return .5 * distribution(cosine / TEMPERATURE) + .5 * distribution(co / TEMPERATURE)


def serialize_array(array, rnd, client, kind):
    header = struct.pack('<4sIHHI', b'DENS', rnd, client, kind, array.size)
    packet = header + np.ascontiguousarray(array, dtype=np.uint8).tobytes()
    if len(packet) != 16 + array.size:
        raise ValueError('Invalid packet size')
    return np.frombuffer(packet, dtype=np.uint8, offset=16).reshape(array.shape).copy(), len(packet)




def wire_scores(cosine, membership, queries, candidates, variant):
    if variant.startswith('co'):
        q = membership.astype(np.float64)
        total = q.sum(axis=1, keepdims=True)
        q = np.divide(q, total, out=np.full_like(q, 1 / q.shape[1]), where=total != 0)
        co = (q[queries, None] * q[candidates]).sum(axis=2)
        return distribution(co / TEMPERATURE)
    if 'exp' not in variant:
        return teacher_from_wire(cosine, membership, queries, candidates)
    cos = cosine.astype(np.float64) / 127.5 - 1
    q = membership.astype(np.float64)
    totals = q.sum(axis=1, keepdims=True)
    q = np.divide(q, totals, out=np.full_like(q, 1 / q.shape[1]), where=totals != 0)
    co = (q[queries, None] * q[candidates]).sum(axis=2)
    # Common fixed shift, not a per-client row maximum: preserves evidence scale.
    return np.exp((cos - 1) / TEMPERATURE), np.exp((co - 1) / TEMPERATURE)


def aggregate(scores, index, scope, variant):
    selected = [scores[index]] if scope == 'self' else [v for j, v in enumerate(scores) if j != index]
    if 'exp' not in variant:
        return np.mean(selected, axis=0)
    a = np.mean([v[0] for v in selected], axis=0)
    b = np.mean([v[1] for v in selected], axis=0)
    return .5 * a / a.sum(axis=1, keepdims=True) + .5 * b / b.sum(axis=1, keepdims=True)

def train(case, cfg, models, inputs, assessment, edges):
    seed = case['seed']
    variant = case['variant']
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    momentum_models = [copy.deepcopy(c.model).requires_grad_(False) for c in clients] if 'ema' in variant else None
    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4)
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]), decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

    def traffic():
        base = traffic_snapshot(protocol)
        return dict(up_bytes=base['up_bytes'] + up, down_bytes=base['down_bytes'] + down,
                    total_bytes=base['total_bytes'] + up + down, dense_up_bytes=up, dense_down_bytes=down)

    def evaluate(rnd):
        evaluations.append(dict(round=rnd, clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
                                traffic=traffic()))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'], np.random.SeedSequence([seed, 1610, c.index, rnd])))
        codes = []
        for c, x in zip(clients, private, strict=True):
            fits[c.index], code = soft_codes(c, x, public, edges, None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
            codes.append(code)
        protocol.exchange(codes)
        targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
        queries, candidates = graph(seed, rnd, len(public))
        teacher_scores = []
        for i, c in enumerate(clients):
            cosine, membership = encode_teacher(c, public, fits[i], queries, candidates)
            if 'center' in variant:
                with torch.no_grad():
                    zz = c.model.encode(public)
                    zz = F.normalize(zz - zz.mean(dim=0, keepdim=True), dim=1)
                    centered_cos = (zz[queries, None] * zz[candidates]).sum(dim=2).numpy().clip(-1, 1)
                    cosine = np.rint((centered_cos + 1) * 127.5).astype(np.uint8)
            if i:
                cosine, n = serialize_array(cosine, rnd, i, 1)
                membership, m = serialize_array(membership, rnd, i, 2)
                up += n + m
            teacher_scores.append(wire_scores(cosine, membership, queries, candidates, variant))
        teachers = []
        for i in range(len(clients)):
            chosen = aggregate(teacher_scores, i, case['scope'], variant)
            # A row-scaled score preserves small probabilities under 8-bit quantization.
            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255).astype(np.uint8)
            if i:
                code, n = serialize_array(code, rnd, i, 3)
                down += n
            decoded = code.astype(np.float64)
            teachers.append(torch.tensor(decoded / decoded.sum(axis=1, keepdims=True), dtype=torch.float32))
        if variant == 'co_shuffle':
            for i in range(len(teachers)):
                perm = np.random.default_rng(np.random.SeedSequence([seed, 6001, rnd, i])).permutation(len(queries))
                teachers[i] = teachers[i][perm]
        orders = []
        for c, values, teacher in zip(clients, targets, teachers, strict=True):
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
            for step, ids in enumerate(order.reshape(-1, cfg['relation_batch'])):
                qrows = np.array_split(np.arange(len(queries)), cfg['public_steps'])[step]
                vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                left, right = inverse.reshape(-1, 2).T
                c.public_optimizer.zero_grad(set_to_none=True)
                features = c.model.encode(public[vertices])
                similarity = (features[left] * features[right]).sum(dim=1)
                target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                z = c.model.encode(public[all_ids])
                qindex = np.searchsorted(all_ids, queries[qrows])
                cindex = np.searchsorted(all_ids, candidates[qrows])
                if 'center' in variant:
                    z = F.normalize(z - z.mean(dim=0, keepdim=True), dim=1)
                if momentum_models is not None:
                    momentum = .99 if '99' in variant else .9
                    with torch.no_grad():
                        for old, current in zip(momentum_models[c.index].encoder.parameters(), c.model.encoder.parameters(), strict=True):
                            old.mul_(momentum).add_(current, alpha=1-momentum)
                        anchor_features = momentum_models[c.index].encode(public[all_ids])
                    keys = anchor_features[cindex]
                else:
                    keys = z[cindex].detach() if 'stop' in variant else z[cindex]
                logits = (z[qindex, None] * keys).sum(dim=2) / TEMPERATURE
                loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite loss')
                loss.backward()
                c.public_optimizer.step()
        if traffic()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError('Actual wire cap reached')
        rows.append(dict(round=rnd, schedule=schedule_digest(orders), traffic=traffic(),
                         teacher_entropy=float(np.mean([-(t.numpy() * np.log(t.numpy().clip(1e-12))).sum(axis=1).mean() for t in teachers]))))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {case['partition']} {case['scope']} {rnd}/{cfg['rounds']}", flush=True)
    return dict(case=case, initial=initial, rows=rows, evaluations=evaluations, traffic=traffic())




def run_research_case(args):
    seed, partition, data_dir, out, rounds, variants, scopes, manifest_hash = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, False)
        cfg = dict(config(seed, False), public_encoder_lr=.1, rounds=rounds, max_bytes=120_000_000)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        reference = None
        rows, receipts = [], {}
        for variant in variants:
            for scope in scopes:
                case = dict(seed=seed, partition=partition, scope=scope, variant=variant)
                run = train(case, cfg, models, inputs, assessment, edges)
                signatures = (run['initial'], [r['schedule'] for r in run['rows']])
                if reference is None:
                    reference = signatures
                elif signatures != reference:
                    raise ValueError('Initial state or sampling schedule not paired')
                run.update(provenance=provenance, manifest_sha256=manifest_hash)
                path = out / 'runs' / f'{seed}_{partition}_{variant}_{scope}.json'
                write(path, run)
                receipts[path.name] = sha(path)
                for point in run['evaluations']:
                    row = dict(**case, round=point['round'], bytes=point['traffic']['total_bytes'])
                    for metric in ('encoder', 'native'):
                        for measure in ('acc', 'nmi', 'ari', 'largest'):
                            row[f'{metric}_{measure}'] = float(np.mean([c[metric][measure] for c in point['clients']]))
                        row[f'{metric}_worst'] = min(c[metric]['acc'] for c in point['clients'])
                    rows.append(row)
        return rows, receipts


def main():
    parser = argparse.ArgumentParser(description='Short-only mechanism screening; no automatic full training')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='dirichlet_0.1')
    parser.add_argument('--variants', default='baseline,exp,stop,exp_stop')
    parser.add_argument('--scopes', default='peers')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.jobs < 1:
        parser.error('Short research requires 1..100 rounds and positive jobs')
    variants, scopes = args.variants.split(','), args.scopes.split(',')
    if any(v not in ('baseline', 'exp', 'stop', 'exp_stop', 'co', 'co_shuffle', 'center', 'center_exp', 'ema90', 'ema99', 'co_ema90') for v in variants):
        parser.error('Unknown variant')
    if any(v not in ('self', 'peers') for v in scopes):
        parser.error('Unknown scope')
    seeds = [int(s) for s in args.seeds.split(',')]
    parts = args.partitions.split(',')
    if any(p not in ('iid', 'dirichlet_0.1') for p in parts):
        parser.error('Unknown partition')
    out, data_dir = args.output.resolve(), args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out) or (out.exists() and any(out.iterdir())):
        parser.error('Use a new empty output separate from data')
    cfgs = {str(s): dict(config(s, False), public_encoder_lr=.1, rounds=args.rounds, max_bytes=120_000_000) for s in seeds}
    for cfg in cfgs.values():
        if len(cfg['widths']) != 6 or cfg['public_size'] != 512 or cfg['classes'] != 10:
            parser.error('Byte upper bound requires pinned 6 clients, 512 public samples, 10 classes')
    manifest = dict(options=vars(args) | dict(output=str(out), data_dir=str(data_dir)),
                    configs=cfgs, source_sha256=sha(Path(__file__)),
                    dependencies={name: sha(ROOT/name) for name in (
                        'experiments/mnist_dense_teacher/run.py', 'experiments/mnist_trainable_relations/engine.py',
                        'experiments/mnist_soft_teacher/run.py', 'experiments/mnist_soft_teacher/wire.py',
                        'experiments/public_scaling/codec.py', 'experiments/public_scaling/protocol.py',
                        'experiments/mnist_cold_start/run.py', 'experiments/mnist_external_comparison/data.py')},
                    full_300_wire_upper_bound=94_835_510,
                    note='Self control replaces only dense peer teacher; fixed 4bit channel remains shared')
    write(out / 'manifest.json', manifest)
    cases = [(s,p,data_dir,out,args.rounds,variants,scopes,sha(out/'manifest.json')) for s,p in itertools.product(seeds,parts)]
    if args.jobs == 1:
        configure_threads()
        results = [run_research_case(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs,len(cases)), initializer=configure_threads) as pool:
            results = list(pool.map(run_research_case,cases))
    rows, receipts = [], {}
    for rr,hh in results:
        rows.extend(rr); receipts.update(hh)
    save_csv(out/'curves.csv',rows,list(rows[0]))
    write(out/'completed.json',dict(manifest_sha256=sha(out/'manifest.json'),runs=receipts,report_sha256=sha(out/'curves.csv')))
    print('Completed short research:',out,flush=True)


if __name__ == '__main__':
    main()
