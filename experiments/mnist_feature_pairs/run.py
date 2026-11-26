"""Train with fixed oracle relations on encoder features."""

import argparse
import hashlib
import time
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.engine import shuffled_targets
from experiments.mnist_cold_start.run import PARTITIONS, SEEDS, config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_trainable_relations.engine import Client
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import hard_relations, make_matching


OUTPUT = ROOT / 'outputs' / 'mnist_feature_pairs'
REFERENCE = ROOT / 'outputs' / 'mnist_trainable_relations' / 'results_full'
METHODS = ('oracle_feature', 'shuffled_feature')


def parameters(client):
    return [p.detach().clone() for p in client.model.encoder.parameters()]


def distance(client, before):
    return float(sum((p.detach() - b).double().square().sum().item()
                     for p, b in zip(client.model.encoder.parameters(), before, strict=True)) ** .5)


def pair_metrics(client, data, edges, truth):
    with torch.no_grad():
        z = client.model.encode(data)
        similarity = (z[edges[:, 0]] * z[edges[:, 1]]).sum(dim=1).numpy()
    positive = similarity[truth == 1]
    negative = similarity[truth == 0]
    if not len(positive) or not len(negative):
        raise ValueError('Pair evaluation requires both classes')
    return dict(positive_mean=float(positive.mean()), negative_mean=float(negative.mean()),
                separation=float(positive.mean() - negative.mean()),
                positives=len(positive), negatives=len(negative))


def train(case, cfg, models, inputs, assessment, edges, truth, test_edges):
    seed = cfg['seed']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, inputs['private'], strict=True))]
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(inputs['public']), degree=1,
                                                  public_edge_batch=cfg['relation_batch']),
                           policy='fixed', steps=cfg['public_steps'])
    test_truth = hard_relations(assessment['truth'].numpy(), test_edges)
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))
    rows, evaluations = [], []
    checkpoints = evaluation_rounds(cfg['rounds'])

    def evaluate(rnd):
        entries = []
        for c, x in zip(clients, inputs['private'], strict=True):
            metrics = c.evaluate(x, assessment)
            metrics['train_pairs'] = pair_metrics(c, inputs['public'], edges, truth)
            metrics['test_pairs'] = pair_metrics(c, assessment['test'], test_edges, test_truth)
            entries.append(metrics)
        evaluations.append(dict(round=rnd, clients=entries))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        private_moves, public_moves, losses, orders = [], [], [], []
        changed = 0
        start = time.perf_counter()
        for c, x in zip(clients, inputs['private'], strict=True):
            order = batches(len(x), cfg['ae_batch_size'], np.random.SeedSequence([seed, 1610, c.index, rnd]))
            before = parameters(c)
            c.update_private(x, order)
            private_moves.append(distance(c, before))
        private_seconds = time.perf_counter() - start
        start = time.perf_counter()
        for c in clients:
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
            targets = truth.astype(np.float64)
            if case['method'] == 'shuffled_feature':
                targets = shuffled_targets(targets, order, spec.config, seed, c.index, rnd)
                changed += int(np.count_nonzero(targets[order] != truth[order]))
            before = parameters(c)
            for offset in range(0, len(order), cfg['relation_batch']):
                ids = order[offset:offset + cfg['relation_batch']]
                vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                left, right = inverse.reshape(-1, 2).T
                c.public_optimizer.zero_grad(set_to_none=True)
                z = c.model.encode(inputs['public'][vertices])
                sim = (z[left] * z[right]).sum(dim=1)
                target = torch.tensor(targets[ids], dtype=sim.dtype)
                # Equal weights per pair, with margin 0.5 for negative pairs.
                loss = (target * (1 - sim) + (1 - target) * F.relu(sim - .5).square()).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite public loss')
                loss.backward()
                c.public_optimizer.step()
                losses.append(float(loss.detach()))
            public_moves.append(distance(c, before))
        rows.append(dict(round=rnd, private_encoder_displacement=private_moves,
                         public_encoder_displacement=public_moves, public_loss=mean(losses),
                         public_schedule_sha256=schedule_digest(orders), shuffled_positions_changed=changed,
                         private_seconds=private_seconds, public_seconds=time.perf_counter() - start))
        if rnd in checkpoints:
            evaluate(rnd)
        if rnd % 50 == 0 or rnd == cfg['rounds']:
            print(f'{seed} {case["partition"]} {case["method"]} {rnd}/{cfg["rounds"]}', flush=True)
    return dict(case=case, initial=initial, final_encoder=model_digest([c.model.encoder for c in clients]),
                rows=rows, evaluations=evaluations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=('full', 'smoke'), default='full')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    smoke = args.preset == 'smoke'
    out = (args.output or OUTPUT / f'results_{args.preset}').resolve()
    data_root = args.data_dir.resolve()
    if out.is_relative_to(data_root) or data_root.is_relative_to(out):
        parser.error('Output and data directory must be separate')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    configs = {str(s): dict(config(s, smoke), public_encoder_lr=.01) for s in SEEDS}
    source_paths = [Path(__file__), ROOT / 'experiments/mnist_trainable_relations/engine.py',
                    ROOT / 'experiments/mnist_external_comparison/data.py',
                    ROOT / 'experiments/mnist_cold_start/engine.py',
                    ROOT / 'experiments/public_budget/student.py']
    manifest = dict(configs=configs, source={str(p): sha(p) for p in source_paths},
                    preset=args.preset, torch=str(torch.__version__), numpy=np.__version__,
                    data=None if smoke else str(data_root), margin=.5)
    marker = out / 'manifest.json'
    if marker.exists() and (not args.resume or read(marker) != manifest):
        parser.error('Output exists or source/configuration changed; choose another output')
    if not marker.exists() and out.exists() and any(out.iterdir()):
        parser.error('Output must be empty')
    data = load_images(data_root, args.download, smoke)
    write(marker, manifest)
    manifest_hash = sha(marker)
    curves, pairs, receipts = [], [], {}
    with threadpool_limits(1):
        for seed in SEEDS:
            cfg = configs[str(seed)]
            edges = make_matching(cfg['public_size'], seed)
            for partition in PARTITIONS:
                models, inputs, assessment, provenance = prepare(cfg, partition, data)
                truth = hard_relations(data[1].numpy()[provenance['ids']['public']], edges)
                test_edges = make_matching(len(assessment['test']), seed + 9173)
                group = {}
                for method in METHODS:
                    case = dict(seed=seed, partition=partition, method=method)
                    path = out / 'runs' / f'{seed}_{partition}_{method}.json'
                    receipt = path.with_suffix('.sha256.json')
                    expected = dict(case=case, provenance=provenance, manifest_sha256=manifest_hash)
                    if args.resume and path.exists() and receipt.exists():
                        if read(receipt)['sha256'] != sha(path):
                            raise ValueError('Result checksum mismatch')
                        result = read(path)
                        if any(result[k] != v for k, v in expected.items()):
                            raise ValueError('Result inputs changed')
                    else:
                        started = time.perf_counter()
                        result = train(case, cfg, models, inputs, assessment, edges, truth, test_edges)
                        result.update(expected, wall_seconds=time.perf_counter()-started)
                        write(path, result)
                        write(receipt, dict(sha256=sha(path)))
                    group[method] = result
                    receipts[path.name] = sha(path)
                a, b = (group[m] for m in METHODS)
                if a['initial'] != b['initial'] or any(
                        x['public_schedule_sha256'] != y['public_schedule_sha256']
                        for x, y in zip(a['rows'], b['rows'], strict=True)):
                    raise ValueError('Paired initialization or public schedules differ')
                if not smoke:
                    previous_path = REFERENCE / 'runs' / f'{seed}_{partition}_local.json'
                    previous = read(previous_path)
                    old_init = dict(encoder=previous['initial_encoder_sha256'], head=previous['initial_head_sha256'],
                                    decoder=previous['initial_decoder_sha256'], pseudo=previous['private_pseudo_sha256'])
                    if old_init != a['initial'] or any(previous['provenance'][key] != value
                                                       for key, value in provenance.items()):
                        raise ValueError('Previous reference inputs or initial state differ')
                for method, result in group.items():
                    for point in result['evaluations']:
                        clients = point['clients']
                        line = dict(seed=seed, partition=partition, method=method, round=point['round'])
                        for name in ('encoder', 'native'):
                            for metric in ('acc', 'nmi', 'ari'):
                                line[f'{name}_{metric}_pct'] = 100 * mean(c[name][metric] for c in clients)
                            line[f'{name}_worst_largest_pct'] = 100 * max(c[name]['largest'] for c in clients)
                        for name in ('train_pairs', 'test_pairs'):
                            for metric in ('positive_mean', 'negative_mean', 'separation'):
                                line[f'{name}_{metric}'] = mean(c[name][metric] for c in clients)
                        curves.append(line)
                for x, y in zip(a['evaluations'], b['evaluations'], strict=True):
                    pairs.append(dict(seed=seed, partition=partition, round=x['round'],
                                      encoder_acc_delta_pp=100*(mean(c['encoder']['acc'] for c in x['clients'])-
                                                                  mean(c['encoder']['acc'] for c in y['clients'])),
                                      test_pair_gap_delta=mean(c['test_pairs']['separation'] for c in x['clients'])-
                                                          mean(c['test_pairs']['separation'] for c in y['clients'])))
    for name, rows in (('curves', curves), ('paired', pairs)):
        save_csv(out / f'{name}.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=manifest_hash, runs=receipts))
    print(f'Finished {len(receipts)} runs at {out}', flush=True)


if __name__ == '__main__':
    main()
