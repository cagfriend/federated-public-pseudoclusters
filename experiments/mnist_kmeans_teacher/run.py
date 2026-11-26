"""Compare native and private-feature KMeans teachers with matched training."""

import argparse
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import PARTITIONS, SEEDS, config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_feature_votes import run as base
from experiments.mnist_trainable_relations.engine import Client, fit_clusters
from experiments.public_scaling.certification import hard_relations, make_matching
from experiments.snapshot_external_comparison.run import sources

OUTPUT = ROOT / 'outputs/mnist_kmeans_teacher'
REFERENCE = ROOT / 'outputs/mnist_feature_votes/results_full'
METHODS = ('native_aggregate', 'kmeans_aggregate', 'kmeans_self')


def run_case(case, cfg, models, inputs, assessment, edges, truth, test_edges):
    teacher_cost = []
    fit_cost = []

    class TeacherClient(Client):
        def teacher(self, public, graph):
            if case['method'] == 'native_aggregate':
                return super().teacher(public, graph)
            start = time.perf_counter()
            with torch.no_grad():
                private_features = self.model.encode(inputs['private'][self.index]).double().numpy()
                public_features = self.model.encode(public).double().numpy()
            feature_done = time.perf_counter()
            model = fit_clusters(private_features, cfg, self.index)
            labels = model.predict(public_features)
            bits = hard_relations(labels, graph)
            teacher_cost.append(time.perf_counter() - start)
            fit_cost.append(time.perf_counter() - feature_done)
            return bits

    base.Client = TeacherClient
    mode = 'self' if case['method'] == 'kmeans_self' else 'aggregate'
    engine_case = dict(seed=case['seed'], partition=case['partition'], method=mode)
    run = base.train(engine_case, cfg, models, inputs, assessment, edges, truth, test_edges, None)
    run['case'] = case
    if mode == 'self' and any(run['traffic'].values()):
        raise ValueError('Self-only method must have zero communication')
    if case['method'] != 'native_aggregate':
        count = len(cfg['widths'])
        if len(teacher_cost) != cfg['rounds'] * count:
            raise ValueError('Missing teacher cost records')
        for i, row in enumerate(run['rows']):
            row['kmeans_teacher_seconds_by_client'] = teacher_cost[i*count:(i+1)*count]
            row['kmeans_fit_predict_seconds_by_client'] = fit_cost[i*count:(i+1)*count]
    return run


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
    data_dir = args.data_dir.resolve()
    for protected in (data_dir, REFERENCE.resolve()):
        if out.is_relative_to(protected) or protected.is_relative_to(out):
            parser.error('Output must be separate from data and reference results')
    cfgs = {str(seed): dict(config(seed, smoke), public_encoder_lr=.1) for seed in SEEDS}
    relevant = {'mnist_feature_votes', 'mnist_feature_pairs', 'mnist_trainable_relations',
                'mnist_cold_start', 'mnist_external_comparison', 'external_pilot', 'public_budget',
                'public_scaling', 'quantity_heterogeneity', 'noniid_clustering', 'snapshot_external_comparison'}
    source_hashes = {k: v for k, v in sources().items() if Path(k).parts[1] in relevant}
    source_hashes[str(Path(__file__).resolve())] = sha(Path(__file__))
    source_hashes[str(Path(base.__file__).resolve())] = sha(Path(base.__file__))
    ref_marker = None if smoke else sha(REFERENCE / 'completed.json')
    manifest = dict(preset=args.preset, configs=cfgs, methods=METHODS, sources=source_hashes,
                    reference_completion_sha256=ref_marker, torch=str(torch.__version__), numpy=np.__version__,
                    data=None if smoke else str(data_dir))
    # JSON converts tuples to lists; use the same representation for resume checks.
    manifest['methods'] = list(METHODS)
    marker = out / 'manifest.json'
    if marker.exists() and (not args.resume or read(marker) != manifest):
        parser.error('Use --resume with unchanged configuration and sources, or choose a new output')
    if not marker.exists() and out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = load_images(data_dir, args.download, smoke)
    write(marker, manifest)
    manifest_hash = sha(marker)
    curves, clients_csv, pairs, quality, receipts = [], [], [], [], {}
    with threadpool_limits(1):
        for seed in SEEDS:
            cfg = cfgs[str(seed)]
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
                        if read(receipt) != {'sha256': sha(path)}:
                            raise ValueError('Run checksum mismatch')
                        result = read(path)
                        if any(result[k] != v for k, v in expected.items()):
                            raise ValueError('Run configuration mismatch')
                    else:
                        start = time.perf_counter()
                        result = run_case(case, cfg, models, inputs, assessment, edges, truth, test_edges)
                        result.update(expected, wall_seconds=time.perf_counter()-start)
                        write(path, result)
                        write(receipt, {'sha256': sha(path)})
                    group[method] = result
                    receipts[path.name] = sha(path)
                anchor = group['native_aggregate']
                for method, run in group.items():
                    if run['initial'] != anchor['initial']:
                        raise ValueError('Initial models differ')
                    if [e['round'] for e in run['evaluations']] != sorted(evaluation_rounds(cfg['rounds'])):
                        raise ValueError('Missing evaluation checkpoints')
                    if len(run['rows']) != cfg['rounds'] or any(a['public_schedule_sha256'] != b['public_schedule_sha256']
                       for a, b in zip(run['rows'], anchor['rows'], strict=True)):
                        raise ValueError('Round count or edge schedule mismatch')
                    for point in run['evaluations']:
                        item = dict(seed=seed, partition=partition, method=method, round=point['round'], **point['traffic'])
                        for view in ('encoder', 'native'):
                            entries = [c[view] for c in point['clients']]
                            for metric in ('acc', 'nmi', 'ari'):
                                item[f'{view}_{metric}_pct'] = 100 * mean(e[metric] for e in entries)
                            item[f'{view}_worst_acc_pct'] = 100 * min(e['acc'] for e in entries)
                            item[f'{view}_single_clients'] = sum(e['occupied'] == 1 for e in entries)
                            item[f'{view}_largest_pct'] = 100 * max(e['largest'] for e in entries)
                        curves.append(item)
                        for client in point['clients']:
                            row = dict(seed=seed, partition=partition, method=method, round=point['round'], client=client['client'])
                            for view in ('encoder', 'native'):
                                for key in ('acc', 'nmi', 'ari', 'occupied', 'largest'):
                                    row[f'{view}_{key}'] = client[view][key]
                            clients_csv.append(row)
                    for row in run['rows']:
                        bits = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(x), dtype=np.uint8),
                                            bitorder='little', count=len(edges)) for x in row['teacher_bits']])
                        tp = int((bits * truth).sum())
                        predicted = int(bits.sum())
                        quality.append(dict(seed=seed, partition=partition, method=method, round=row['round'],
                            predicted_same=predicted, true_positive=tp, actual_same=int(truth.sum())*len(bits),
                            teacher_seconds=row['teacher_seconds'],
                            kmeans_fit_predict_seconds=sum(row.get('kmeans_fit_predict_seconds_by_client', [])),
                            up_bytes=row['traffic']['up_bytes'], down_bytes=row['traffic']['down_bytes']))
                if not smoke:
                    completion = read(REFERENCE / 'completed.json')
                    oldname = f'{seed}_{partition}_aggregate.json'
                    oldpath = REFERENCE / 'runs' / oldname
                    if sha(REFERENCE / 'manifest.json') != completion['manifest_sha256'] or sha(oldpath) != completion['runs'][oldname]:
                        raise ValueError('Historical reference checksum mismatch')
                    old = read(oldpath)
                    if (anchor['initial'] != old['initial'] or anchor['provenance'] != old['provenance'] or
                        anchor['final_encoder'] != old['final_encoder'] or
                        any(a['teacher_bits'] != b['teacher_bits'] for a, b in zip(anchor['rows'], old['rows'], strict=True))):
                        raise ValueError('Native aggregate differs from historical trajectory')
                for point in anchor['evaluations']:
                    rnd = point['round']
                    current = next(x for x in curves if (x['seed'], x['partition'], x['method'], x['round']) ==
                                   (seed, partition, 'kmeans_aggregate', rnd))
                    for comparison in ('native_aggregate', 'kmeans_self'):
                        other = next(x for x in curves if (x['seed'], x['partition'], x['method'], x['round']) ==
                                     (seed, partition, comparison, rnd))
                        pairs.append(dict(seed=seed, partition=partition, round=rnd, baseline=comparison,
                            encoder_acc_delta_pp=current['encoder_acc_pct']-other['encoder_acc_pct'],
                            worst_acc_delta_pp=current['encoder_worst_acc_pct']-other['encoder_worst_acc_pct'],
                            extra_total_bytes=current['total_bytes']-other['total_bytes']))
    for name, rows in (('curves', curves), ('clients', clients_csv), ('paired', pairs), ('teacher_rounds', quality)):
        save_csv(out / f'{name}.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=manifest_hash, runs=receipts,
                                      reports={name: sha(out / f'{name}.csv') for name in ('curves','clients','paired','teacher_rounds')}))
    print(f'Finished {len(receipts)} trajectories: {out}', flush=True)


if __name__ == '__main__':
    main()
