"""Train paired federated and local students on quantized soft co-clustering."""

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
from experiments.mnist_teacher_refresh.run import OUTPUT as HARD_OUTPUT
from experiments.mnist_trainable_relations.engine import Client, fit_clusters, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

from .wire import ScoreProtocol

OUTPUT = ROOT / 'outputs/mnist_soft_teacher'
REFERENCE = HARD_OUTPUT / 'results_full'
PRECISIONS = (4, 8, 16)
SCOPES = ('aggregate', 'self')
CENTER_PERIOD = 5


def distances(features, centers):
    squared = (features ** 2).sum(axis=1, keepdims=True) + (centers ** 2).sum(axis=1)
    return (squared - 2 * (features @ centers.T)).clip(min=0)


@torch.no_grad()
def soft_codes(client, private, public, edges, previous_fit, maximum):
    if previous_fit is None:
        features = client.model.encode(private).double().numpy()
        centers = fit_clusters(features, client.cfg, client.index).cluster_centers_
        nearest = np.partition(distances(features, centers), 1, axis=1)[:, :2]
        # At the median private nearest-center gap, the top two odds are 4:1.
        temperature = max(float(np.median(nearest[:, 1] - nearest[:, 0])) / np.log(4), 1e-8)
    else:
        centers, temperature = previous_fit
    squared = distances(client.model.encode(public).double().numpy(), centers)
    weights = np.exp(-(squared - squared.min(axis=1, keepdims=True)) / temperature)
    probabilities = weights / weights.sum(axis=1, keepdims=True)
    left, right = edges.T
    scores = (probabilities[left] * probabilities[right]).sum(axis=1)
    codes = np.rint(scores.clip(0, 1) * maximum).astype(np.uint16)
    return (centers, temperature), codes


def train(case, cfg, models, inputs, assessment, edges):
    seed, bits = case['seed'], case['bits']
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    protocol = (ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), bits)
                if case['scope'] == 'aggregate' else None)
    maximum = (1 << bits) - 1
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]), decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    evaluations, rows = [], []
    fits = [None] * len(clients)
    checkpoints = evaluation_rounds(cfg['rounds'])
    previous = setup = traffic_snapshot(protocol)

    def evaluate(round_number):
        metrics = [c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)]
        evaluations.append(dict(round=round_number, clients=metrics, traffic=traffic_snapshot(protocol)))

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
        if protocol is not None:
            protocol.exchange(codes)
            expected = np.sum(codes, axis=0, dtype=np.uint32)
            if any(not np.array_equal(x, expected) for x in protocol.client_counts):
                raise ValueError('Decoded sum differs from client codes')
            targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
        else:
            targets = [x.astype(np.float64) / maximum for x in codes]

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
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite public loss')
                loss.backward()
                c.public_optimizer.step()

        current = traffic_snapshot(protocol)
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
                setup=setup, traffic=current, final_encoder=model_digest([c.model.encoder for c in clients]))


def accuracy(point):
    values = [client['encoder']['acc'] * 100 for client in point['clients']]
    return mean(values), min(values)


def collect_reports(group, seed, partition, curves, pairs):
    timelines = {}
    for (bits, scope), run in group.items():
        timelines[bits, scope] = {point['round']: point for point in run['evaluations']}
        for point in run['evaluations']:
            acc, worst = accuracy(point)
            curves.append(dict(seed=seed, partition=partition, bits=bits, scope=scope, round=point['round'],
                               encoder_acc_pct=acc, worst_acc_pct=worst, **point['traffic']))
    for bits in sorted({bits for bits, _ in group}):
        for rnd, aggregate in timelines[bits, 'aggregate'].items():
            local = timelines[bits, 'self'][rnd]
            acc, worst = accuracy(aggregate)
            self_acc, self_worst = accuracy(local)
            hard = timelines.get((1, 'aggregate'), {}).get(rnd)
            hard_self = timelines.get((1, 'self'), {}).get(rnd)
            traffic = aggregate['traffic']
            pairs.append(dict(seed=seed, partition=partition, bits=bits, round=rnd,
                              aggregate_acc_pct=acc, self_acc_pct=self_acc,
                              cross_client_gain_pp=acc - self_acc,
                              worst_client_gain_pp=worst - self_worst,
                              acc_vs_1bit_pp=None if hard is None else acc - accuracy(hard)[0],
                              gain_vs_1bit_pp=None if hard is None else (acc - self_acc)
                              - (accuracy(hard)[0] - accuracy(hard_self)[0]),
                              bytes_vs_1bit=None if hard is None else traffic['total_bytes'] - hard['traffic']['total_bytes'],
                              **traffic))


def configure_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def run_group(seed, partition, cfg, data_dir, smoke, out, reference, resume, manifest_hash):
    data = load_images(data_dir, False, smoke)
    curves, pairs, receipts = [], [], {}
    with threadpool_limits(1):
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        group = {}
        if reference is not None:
            for scope in SCOPES:
                historical = REFERENCE / 'runs' / f'{seed}_{partition}_center5_{scope}.json'
                if sha(historical) != reference['runs'][historical.name]:
                    raise ValueError('Historical trajectory checksum mismatch')
                run = read(historical)
                if run['provenance'] != provenance:
                    raise ValueError('Historical dataset differs')
                group[1, scope] = run
        for bits, scope in itertools.product(PRECISIONS, SCOPES):
            case = dict(seed=seed, partition=partition, bits=bits, scope=scope)
            path = out / 'runs' / f'{seed}_{partition}_{bits}bit_{scope}.json'
            receipt = path.with_suffix('.sha256.json')
            expected = dict(case=case, provenance=provenance, manifest_sha256=manifest_hash)
            if resume and path.exists() and receipt.exists():
                if read(receipt) != {'sha256': sha(path)}:
                    raise ValueError('Run checksum mismatch')
                run = read(path)
                if any(run[k] != v for k, v in expected.items()):
                    raise ValueError('Run provenance mismatch')
            else:
                run = train(case, cfg, models, inputs, assessment, edges)
                run.update(expected)
                write(path, run)
                write(receipt, {'sha256': sha(path)})
            group[bits, scope] = run
            receipts[path.name] = sha(path)
        anchor = next(iter(group.values()))
        schedule = [row['public_schedule_sha256'] for row in anchor['rows']]
        for (_, scope), run in group.items():
            if (run['initial'] != anchor['initial']
                    or len(schedule) != cfg['rounds']
                    or [row['public_schedule_sha256'] for row in run['rows']] != schedule
                    or [p['round'] for p in run['evaluations']] != sorted(evaluation_rounds(cfg['rounds']))):
                raise ValueError('Initial state, student schedule or checkpoints differ')
            if scope == 'self' and any(run['traffic'].values()):
                raise ValueError('Self-only training unexpectedly communicates')
        collect_reports(group, seed, partition, curves, pairs)
    return curves, pairs, receipts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=('smoke', 'full'), default='full')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--resume', action='store_true')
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
    sources = ('mnist_soft_teacher/run.py', 'mnist_soft_teacher/wire.py', 'public_scaling/codec.py',
               'public_scaling/protocol.py', 'mnist_trainable_relations/engine.py', 'public_budget/student.py',
               'mnist_cold_start/run.py', 'mnist_external_comparison/data.py', 'external_pilot/common.py')
    manifest = dict(preset=args.preset, configs=configs, bits=list(PRECISIONS), scopes=list(SCOPES),
                    center_period=CENTER_PERIOD, data_dir=None if smoke else str(data_dir),
                    torch=str(torch.__version__), numpy=np.__version__, sklearn=sklearn.__version__,
                    reference=None if smoke else sha(REFERENCE / 'completed.json'),
                    sources={p: sha(experiments / p) for p in sources})
    marker = out / 'manifest.json'
    if marker.exists() and (not args.resume or read(marker) != manifest):
        parser.error('Use --resume with identical code and configuration, or choose a fresh output')
    if not marker.exists() and out.exists() and any(out.iterdir()):
        parser.error('Output must be empty')
    write(marker, manifest)
    manifest_hash = sha(marker)
    curves, pairs, receipts = [], [], {}
    cases = [(seed, partition, configs[str(seed)], data_dir, smoke, out, reference, args.resume, manifest_hash)
             for seed, partition in itertools.product(SEEDS, PARTITIONS)]
    if args.jobs == 1:
        configure_threads()
        results = [run_group(*case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)), initializer=configure_threads) as workers:
            futures = [workers.submit(run_group, *case) for case in cases]
            results = [future.result() for future in futures]
    for group_curves, group_pairs, group_receipts in results:
        curves.extend(group_curves)
        pairs.extend(group_pairs)
        receipts.update(group_receipts)
    for name, records in (('curves', curves), ('paired', pairs)):
        save_csv(out / f'{name}.csv', records, list(records[0]))
    write(out / 'completed.json', dict(manifest_sha256=manifest_hash, runs=receipts,
          reports={name: sha(out / f'{name}.csv') for name in ('curves', 'paired')}))
    print(f'Finished {len(receipts)} new trajectories in {out}', flush=True)


if __name__ == '__main__':
    main()
