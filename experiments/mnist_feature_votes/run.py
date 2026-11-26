"""Compare federated, self and shuffled hard relation targets."""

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
from experiments.mnist_feature_pairs.run import distance, pair_metrics, parameters
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import hard_relations, make_matching
from experiments.public_scaling.protocol import RelationProtocol
from experiments.snapshot_external_comparison.run import sources

OUTPUT = ROOT / 'outputs' / 'mnist_feature_votes'
METHODS = ('aggregate', 'self', 'shuffled')
HISTORICAL = ROOT / 'outputs' / 'mnist_feature_dose' / 'results_full'


def train(case, cfg, models, inputs, assessment, edges, public_truth, test_edges, replay):
    seed, method = case['seed'], case['method']
    clients = [Client(model, x, cfg, i) for i, (model, x) in
               enumerate(zip(models, inputs['private'], strict=True))]
    protocol = RelationProtocol(edges, len(inputs['public']), cfg['classes'],
                                tuple(cfg['widths']), adaptive=True) if method == 'aggregate' else None
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(inputs['public']), degree=1,
                                                  public_edge_batch=cfg['relation_batch']),
                           policy='fixed', steps=cfg['public_steps'])
    test_truth = hard_relations(assessment['truth'].numpy(), test_edges)
    setup = traffic_snapshot(protocol)
    previous = setup
    rows, evaluations = [], []

    def evaluate(rnd):
        entries = []
        for client, private in zip(clients, inputs['private'], strict=True):
            metrics = client.evaluate(private, assessment)
            metrics['train_pairs'] = pair_metrics(client, inputs['public'], edges, public_truth)
            metrics['test_pairs'] = pair_metrics(client, assessment['test'], test_edges, test_truth)
            entries.append(metrics)
        evaluations.append(dict(round=rnd, clients=entries, traffic=traffic_snapshot(protocol)))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        private_moves, public_moves, orders, losses = [], [], [], []
        start = time.perf_counter()
        for c, private in zip(clients, inputs['private'], strict=True):
            order = batches(len(private), cfg['ae_batch_size'], np.random.SeedSequence([seed, 1610, c.index, rnd]))
            before = parameters(c)
            c.update_private(private, order)
            private_moves.append(distance(c, before))
        private_seconds = time.perf_counter() - start
        start = time.perf_counter()
        bits = [c.teacher(inputs['public'], edges) for c in clients] if method != 'shuffled' else None
        teacher_seconds = time.perf_counter() - start
        start = time.perf_counter()
        counts = None
        if protocol:
            protocol.exchange(bits)
            counts = np.sum(bits, axis=0)
            if any(not np.array_equal(counts, value) for value in protocol.client_counts):
                raise ValueError('Committed counts differ from full teacher recount')
        wire_seconds = time.perf_counter() - start
        start = time.perf_counter()
        changed = 0
        for c in clients:
            order = selected_edges(spec, seed, c.index, rnd)
            if len(order) != cfg['relation_batch'] * cfg['public_steps'] or len(np.unique(order)) != len(order):
                raise ValueError('Unexpected public edge budget')
            orders.append(order)
            if method == 'aggregate':
                targets = protocol.client_counts[c.index].astype(np.float64) / len(clients)
            elif method == 'self':
                targets = bits[c.index].astype(np.float64)
            else:
                source = np.asarray(replay[rnd-1]['aggregate_counts'], dtype=np.float64) / len(clients)
                targets = shuffled_targets(source, order, spec.config, seed, c.index, rnd)
                changed += int(np.count_nonzero(source[order] != targets[order]))
            before = parameters(c)
            for offset in range(0, len(order), cfg['relation_batch']):
                ids = order[offset:offset + cfg['relation_batch']]
                vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                left, right = inverse.reshape(-1, 2).T
                c.public_optimizer.zero_grad(set_to_none=True)
                z = c.model.encode(inputs['public'][vertices])
                similarity = (z[left] * z[right]).sum(dim=1)
                target = torch.tensor(targets[ids], dtype=similarity.dtype)
                loss = (target * (1-similarity) + (1-target) * F.relu(similarity-.5).square()).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite public loss')
                loss.backward()
                c.public_optimizer.step()
                losses.append(float(loss.detach()))
            public_moves.append(distance(c, before))
        current = traffic_snapshot(protocol)
        delta = {k: current[k] - previous[k] for k in current}
        previous = current
        rows.append(dict(round=rnd, traffic=delta, private_seconds=private_seconds,
                         teacher_seconds=teacher_seconds, wire_seconds=wire_seconds,
                         public_seconds=time.perf_counter()-start,
                         private_encoder_displacement=private_moves, public_encoder_displacement=public_moves,
                         public_loss=mean(losses), public_schedule_sha256=schedule_digest(orders),
                         shuffled_positions_changed=changed,
                         teacher_bits=[np.packbits(x, bitorder='little').tobytes().hex() for x in bits] if bits is not None else None,
                         aggregate_counts=counts.tolist() if counts is not None else None))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 50 == 0 or rnd == cfg['rounds']:
            print(f'{seed} {case["partition"]} {method} {rnd}/{cfg["rounds"]}', flush=True)
    final = traffic_snapshot(protocol)
    if any(setup[k] + sum(r['traffic'][k] for r in rows) != final[k] for k in final):
        raise ValueError('Invalid traffic ledger')
    return dict(case=case, initial=initial, final_encoder=model_digest([c.model.encoder for c in clients]),
                setup=setup, traffic=final, rows=rows, evaluations=evaluations)


def audit(group, cfg, provenance):
    ref = group['aggregate']
    for method, run in group.items():
        if run['initial'] != ref['initial'] or run['provenance'] != provenance:
            raise ValueError('Different initialization or inputs')
        if [r['round'] for r in run['rows']] != list(range(1, cfg['rounds']+1)):
            raise ValueError('Incomplete rounds')
        if [p['round'] for p in run['evaluations']] != sorted(evaluation_rounds(cfg['rounds'])):
            raise ValueError('Wrong evaluation rounds')
        if run['evaluations'][0]['clients'] != ref['evaluations'][0]['clients']:
            raise ValueError('Different initial predictions')
        if any(a['public_schedule_sha256'] != b['public_schedule_sha256']
               for a, b in zip(run['rows'], ref['rows'], strict=True)):
            raise ValueError('Different student edge schedule')
        if method != 'aggregate' and any(run['traffic'].values()):
            raise ValueError('Unexpected network traffic')
        if any(r['traffic']['total_bytes'] != r['traffic']['up_bytes']+r['traffic']['down_bytes'] for r in run['rows']):
            raise ValueError('Traffic directions do not add up')
    if not sum(r['shuffled_positions_changed'] for r in group['shuffled']['rows']):
        print('Warning: shuffle did not change any target', flush=True)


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
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (data_root, HISTORICAL.resolve())):
        parser.error('Select a separate output directory')
    cfgs = {str(s): dict(config(s, smoke), public_encoder_lr=.1) for s in SEEDS}
    relevant = {'mnist_feature_votes', 'mnist_feature_pairs', 'mnist_trainable_relations', 'mnist_cold_start',
                'mnist_external_comparison', 'external_pilot', 'public_budget', 'public_scaling',
                'quantity_heterogeneity', 'noniid_clustering', 'snapshot_external_comparison'}
    paths = {k: v for k, v in sources().items() if Path(k).parts[1] in relevant}
    # sources() may only cover older experiment families; include this entry point explicitly.
    paths[str(Path(__file__).resolve())] = sha(Path(__file__))
    manifest = dict(configs=cfgs, methods=list(METHODS), preset=args.preset,
                    sources=paths, data=None if smoke else str(data_root),
                    torch=str(torch.__version__), numpy=np.__version__)
    marker = out / 'manifest.json'
    if marker.exists() and (not args.resume or read(marker) != manifest):
        parser.error('Use --resume with identical code and configuration, or select a fresh output')
    if not marker.exists() and out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = load_images(data_root, args.download, smoke)
    write(marker, manifest)
    manifest_hash = sha(marker)
    curves, paired, vote_quality, receipts = [], [], [], {}
    with threadpool_limits(1):
        for seed in SEEDS:
            cfg = cfgs[str(seed)]
            edges = make_matching(cfg['public_size'], seed)
            for part in PARTITIONS:
                models, inputs, assessment, provenance = prepare(cfg, part, data)
                truth = hard_relations(data[1].numpy()[provenance['ids']['public']], edges)
                test_edges = make_matching(len(assessment['test']), seed + 9173)
                group = {}
                for method in METHODS:
                    case = dict(seed=seed, partition=part, method=method)
                    path = out / 'runs' / f'{seed}_{part}_{method}.json'
                    receipt = path.with_suffix('.sha256.json')
                    expected = dict(case=case, provenance=provenance, manifest_sha256=manifest_hash)
                    if method == 'shuffled':
                        expected['replay_sha256'] = receipts[f'{seed}_{part}_aggregate.json']
                    if args.resume and path.exists() and receipt.exists():
                        if read(receipt) != {'sha256': sha(path)}:
                            raise ValueError('Run checksum mismatch')
                        result = read(path)
                        if any(result[k] != v for k, v in expected.items()):
                            raise ValueError('Run inputs changed')
                    else:
                        started = time.perf_counter()
                        result = train(case, cfg, models, inputs, assessment, edges, truth, test_edges,
                                       group['aggregate']['rows'] if method == 'shuffled' else None)
                        result.update(expected, wall_seconds=time.perf_counter()-started)
                        write(path, result)
                        write(receipt, {'sha256': sha(path)})
                    group[method] = result
                    receipts[path.name] = sha(path)
                audit(group, cfg, provenance)
                if not smoke:
                    old = HISTORICAL / 'runs' / f'{seed}_{part}_lr0.1_oracle_feature.json'
                    completed = read(HISTORICAL / 'completed.json')
                    if (sha(HISTORICAL / 'manifest.json') != completed['manifest_sha256']
                            or sha(old) != completed['runs'][old.name]
                            or read(old.with_suffix('.sha256.json'))['sha256'] != sha(old)):
                        raise ValueError('Historical oracle checksum mismatch')
                    oracle = read(old)
                    if (oracle['initial'] != group['aggregate']['initial'] or oracle['provenance'] != provenance
                            or any(a['public_schedule_sha256'] != b['public_schedule_sha256']
                                   for a, b in zip(oracle['rows'], group['aggregate']['rows'], strict=True))):
                        raise ValueError('Historical oracle does not match paired setup')
                for method, run in group.items():
                    for point in run['evaluations']:
                        cs = point['clients']
                        item = dict(seed=seed, partition=part, method=method, round=point['round'], **point['traffic'])
                        for view in ('encoder', 'native'):
                            for metric in ('acc', 'nmi', 'ari'):
                                item[f'{view}_{metric}_pct'] = 100 * mean(c[view][metric] for c in cs)
                            item[f'{view}_worst_acc_pct'] = 100 * min(c[view]['acc'] for c in cs)
                            item[f'{view}_single_clients'] = sum(c[view]['occupied'] == 1 for c in cs)
                            item[f'{view}_largest_pct'] = 100 * max(c[view]['largest'] for c in cs)
                        for view in ('train_pairs', 'test_pairs'):
                            for metric in ('positive_mean', 'negative_mean', 'separation'):
                                item[f'{view}_{metric}'] = mean(c[view][metric] for c in cs)
                        curves.append(item)
                for row in group['aggregate']['rows']:
                    counts = np.array(row['aggregate_counts'])
                    bits = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(x), dtype=np.uint8),
                                                    bitorder='little', count=len(edges)) for x in row['teacher_bits']])
                    if not np.array_equal(bits.sum(axis=0), counts):
                        raise ValueError('Recorded votes do not match aggregation')
                    for name, positive in (('all_votes', bits.astype(bool)),
                                           ('majority', (counts > len(cfg['widths'])/2)[None, :])):
                        tp = int(np.count_nonzero(positive & truth))
                        pred = int(positive.sum())
                        actual = int(truth.sum()) * len(positive)
                        vote_quality.append(dict(seed=seed, partition=part, round=row['round'], policy=name,
                                                 predicted_same=pred, true_same=actual, true_positive=tp,
                                                 precision=tp/pred if pred else None,
                                                 recall=tp/actual if actual else None))
                for point in group['aggregate']['evaluations']:
                    rnd = point['round']
                    a = next(r for r in curves if (r['seed'], r['partition'], r['method'], r['round']) ==
                             (seed, part, 'aggregate', rnd))
                    for method in ('self', 'shuffled'):
                        b = next(r for r in curves if (r['seed'], r['partition'], r['method'], r['round']) ==
                                 (seed, part, method, rnd))
                        paired.append(dict(seed=seed, partition=part, round=rnd, baseline=method,
                                           encoder_acc_delta_pp=a['encoder_acc_pct']-b['encoder_acc_pct'],
                                           test_separation_delta=a['test_pairs_separation']-b['test_pairs_separation'],
                                           extra_total_bytes=a['total_bytes']-b['total_bytes']))
    for name, items in (('curves', curves), ('paired', paired), ('vote_quality', vote_quality)):
        save_csv(out / f'{name}.csv', items, list(items[0]))
    write(out / 'completed.json', dict(manifest_sha256=manifest_hash, runs=receipts))
    print(f'Finished {len(receipts)} runs in {out}', flush=True)


if __name__ == '__main__':
    main()
