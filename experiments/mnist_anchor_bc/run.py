"""Every-round self versus peer anchor distillation with an identical 4-bit main channel."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import PARTITIONS, SEEDS, config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_soft_teacher.run import OUTPUT as SOFT_OUTPUT, soft_codes, accuracy, configure_threads
from experiments.mnist_trainable_relations.engine import Client, fit_clusters, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

from experiments.mnist_soft_teacher.wire import ScoreProtocol

OUTPUT = ROOT / 'outputs/mnist_anchor_bc'
REFERENCE = SOFT_OUTPUT / 'results_full'
ANCHORS = 32
TEMPERATURE = .1
KL_WEIGHT = 1.
SCOPES = ('B', 'C')
CENTER_PERIOD = 5


@torch.no_grad()
def anchor_codes(client, public, queries, anchors):
    z = client.model.encode(public)
    cosine = z[queries] @ z[anchors].T
    probabilities = (cosine / TEMPERATURE).softmax(dim=1)
    return (probabilities * 255).round().numpy().astype(np.uint16).ravel()


def row_targets(codes):
    rows = codes.reshape(-1, ANCHORS).astype(np.float64)
    totals = rows.sum(axis=1, keepdims=True)
    if np.any(totals == 0):
        raise ValueError('Empty anchor distribution')
    return torch.tensor(rows / totals, dtype=torch.float32)


def combined_traffic(main, auxiliary):
    first, second = traffic_snapshot(main), traffic_snapshot(auxiliary)
    return {k: first[k] + second[k] for k in first}


def train(case, cfg, models, inputs, assessment, edges):
    seed, bits = case['seed'], 4
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), bits)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3931]))
    anchors = np.sort(rng.choice(len(public), ANCHORS, replace=False))
    queries = np.setdiff1d(np.arange(len(public)), anchors)
    query_rows = np.full(len(public), -1)
    query_rows[queries] = np.arange(len(queries))
    graph = np.column_stack((np.repeat(queries, ANCHORS), np.tile(anchors, len(queries))))
    auxiliary = (ScoreProtocol(graph, len(public), cfg['classes'], tuple(cfg['widths']), 8)
                 if case['scope'] == 'C' else None)
    maximum = (1 << bits) - 1
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]), decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    evaluations, rows = [], []
    fits = [None] * len(clients)
    checkpoints = evaluation_rounds(cfg['rounds'])
    previous = setup = combined_traffic(protocol, auxiliary)

    def evaluate(round_number):
        metrics = [c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)]
        evaluations.append(dict(round=round_number, clients=metrics, traffic=combined_traffic(protocol, auxiliary)))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        for c, x in zip(clients, private, strict=True):
            rng = np.random.SeedSequence([seed, 1610, c.index, rnd])
            c.update_private(x, batches(len(x), cfg['ae_batch_size'], rng))
        refresh = (rnd - 1) % CENTER_PERIOD == 0
        codes = []
        for c, x in zip(clients, private, strict=True):
            cached = None if refresh else fits[c.index]
            fits[c.index], vector = soft_codes(c, x, public, edges, cached, maximum)
            codes.append(vector)
        protocol.exchange(codes)
        expected = np.sum(codes, axis=0, dtype=np.uint32)
        if any(not np.array_equal(x, expected) for x in protocol.client_counts):
            raise ValueError('Incorrect main-channel sum')
        targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
        local_anchor = [anchor_codes(c, public, queries, anchors) for c in clients]
        if auxiliary is None:
            teachers = [row_targets(x) for x in local_anchor]
        else:
            auxiliary.exchange(local_anchor)
            teachers = []
            for i, (summed, own) in enumerate(zip(auxiliary.client_counts, local_anchor, strict=True)):
                peers = summed.astype(np.int64) - own
                if not np.array_equal(peers, np.sum(local_anchor[:i] + local_anchor[i+1:], axis=0, dtype=np.int64)):
                    raise ValueError('Incorrect leave-one-out teacher')
                teachers.append(row_targets(peers))
        orders = []
        for c, values in zip(clients, targets, strict=True):
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
            for ids in order.reshape(-1, cfg['relation_batch']):
                vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                left, right = inverse.reshape(-1, 2).T
                c.public_optimizer.zero_grad(set_to_none=True)
                features = c.model.encode(public[vertices])
                similarity = (features[left] * features[right]).sum(dim=1)
                target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                loss = (target * (1 - similarity)
                        + (1 - target) * F.relu(similarity - .5).square()).mean()
                selected = vertices[query_rows[vertices] >= 0]
                if len(selected):
                    positions = np.searchsorted(vertices, selected)
                    logits = features[positions] @ c.model.encode(public[anchors]).T
                    distribution = teachers[c.index][query_rows[selected]]
                    divergence = F.kl_div(F.log_softmax(logits / TEMPERATURE, dim=1),
                                          distribution, reduction='batchmean')
                    loss = loss + KL_WEIGHT * divergence
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite public loss')
                loss.backward()
                c.public_optimizer.step()

        current = combined_traffic(protocol, auxiliary)
        delta = {key: current[key] - previous[key] for key in current}
        rows.append(dict(round=rnd, center_refit=refresh, public_schedule_sha256=schedule_digest(orders),
                         traffic=delta, mean_target=float(np.mean(targets))))
        previous = current
        if rnd in checkpoints:
            evaluate(rnd)
        if rnd % 50 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {case['partition']} {bits}bit {case['scope']} {rnd}/{cfg['rounds']}", flush=True)

    if any(setup[k] + sum(row['traffic'][k] for row in rows) != current[k] for k in current):
        raise ValueError('Traffic ledger mismatch')
    return dict(case=case, initial=initial, evaluations=evaluations, rows=rows,
                setup=setup, traffic=current, main_traffic=traffic_snapshot(protocol),
                anchor_traffic=traffic_snapshot(auxiliary), anchors=anchors.tolist(), final_encoder=model_digest([c.model.encoder for c in clients]))


def run_group(seed, partition, cfg, data_dir, smoke, out, reference, manifest_hash):
    data = load_images(data_dir, False, smoke)
    curves, receipts = [], {}
    with threadpool_limits(1):
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        group = {}
        if reference is not None:
            path = REFERENCE / 'runs' / f'{seed}_{partition}_4bit_aggregate.json'
            if sha(path) != reference['runs'][path.name]:
                raise ValueError('A checksum mismatch')
            group['A'] = read(path)
        for scope in SCOPES:
            case = dict(seed=seed, partition=partition, scope=scope)
            result = train(case, cfg, models, inputs, assessment, edges)
            result.update(provenance=provenance, manifest_sha256=manifest_hash)
            path = out / 'runs' / f'{seed}_{partition}_{scope}.json'
            write(path, result)
            receipts[path.name] = sha(path)
            group[scope] = result
        reference_run = next(iter(group.values()))
        if group['B']['anchors'] != group['C']['anchors']:
            raise ValueError('Different anchors')
        for method, run in group.items():
            if (run['initial'] != reference_run['initial'] or run['provenance'] != provenance
                    or run['evaluations'][0]['clients'] != reference_run['evaluations'][0]['clients']
                    or any(a['public_schedule_sha256'] != b['public_schedule_sha256']
                           for a,b in zip(run['rows'], reference_run['rows'], strict=True))):
                raise ValueError('Unpaired training inputs or schedule')
            if method == 'C' and run['anchor_traffic']['messages'] != 10 + 30 * cfg['rounds']:
                raise ValueError('Anchor exchange frequency mismatch')
            if run['traffic']['total_bytes'] >= 120_000_000:
                raise ValueError('Communication budget exceeded')
        for points in zip(*(r['evaluations'] for r in group.values()), strict=True):
            rnd = points[0]['round']
            row = dict(seed=seed, partition=partition, round=rnd)
            for method, point in zip(group, points, strict=True):
                if point['round'] != rnd:
                    raise ValueError('Unpaired checkpoint')
                row[f'{method}_acc'], row[f'{method}_worst_acc'] = accuracy(point)
                row.update({f'{method}_{key}':v for key,v in point['traffic'].items()})
            row['C_minus_B_pp'] = row['C_acc'] - row['B_acc']
            if 'A' in group:
                row['C_minus_A_pp'] = row['C_acc'] - row['A_acc']
            curves.append(row)
    return curves, receipts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=('smoke', 'full'), default='full')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--jobs', type=int, default=1, help='Independent seed/split workers')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    smoke = args.preset == 'smoke'
    out = (args.output or OUTPUT / f'results_{args.preset}').resolve()
    data_dir = args.data_dir.resolve()
    for path in (data_dir, REFERENCE.resolve()):
        if out.is_relative_to(path) or path.is_relative_to(out):
            parser.error('Output must be separate from the data and reference results')
    reference = None if smoke else read(REFERENCE / 'completed.json')
    if reference is not None and sha(REFERENCE / 'manifest.json') != reference['manifest_sha256']:
        raise ValueError('Historical manifest checksum mismatch')
    configs = {str(seed): dict(config(seed, smoke), public_encoder_lr=.1) for seed in SEEDS}
    if reference is not None and read(REFERENCE / 'manifest.json')['configs'] != configs:
        raise ValueError('Historical training configuration differs')
    if smoke:
        for cfg in configs.values():
            cfg['rounds'] = CENTER_PERIOD + 1
    experiments = Path(__file__).resolve().parents[1]
    sources = ('mnist_anchor_bc/run.py', 'mnist_soft_teacher/run.py', 'mnist_soft_teacher/wire.py',
               'public_scaling/protocol.py', 'public_scaling/codec.py', 'mnist_trainable_relations/engine.py')
    manifest = dict(preset=args.preset, configs=configs, scopes=list(SCOPES), anchors=ANCHORS,
                    temperature=TEMPERATURE, weight=KL_WEIGHT, anchor_bits=8, main_bits=4, sync_every=1,
                    sources={p: sha(experiments / p) for p in sources},
                    reference=None if smoke else sha(REFERENCE / 'completed.json'))
    marker = out / 'manifest.json'
    if out.exists() and any(out.iterdir()):
        parser.error('Choose an empty output directory')
    write(marker, manifest)
    manifest_hash = sha(marker)
    curves, receipts = [], {}
    cases = [(seed, partition, configs[str(seed)], data_dir, smoke, out, reference, manifest_hash)
             for seed, partition in itertools.product(SEEDS, PARTITIONS)]
    if args.jobs == 1:
        configure_threads()
        results = [run_group(*case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)), initializer=configure_threads) as workers:
            futures = [workers.submit(run_group, *case) for case in cases]
            results = [future.result() for future in futures]
    for group_curves, group_receipts in results:
        curves.extend(group_curves)
        receipts.update(group_receipts)
    save_csv(out / 'paired.csv', curves, list(curves[0]))
    write(out / 'completed.json', dict(manifest_sha256=manifest_hash, runs=receipts,
                                       paired_sha256=sha(out / 'paired.csv')))
    print(f'Finished {len(receipts)} new trajectories in {out}', flush=True)


if __name__ == '__main__':
    main()
