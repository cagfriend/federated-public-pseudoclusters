"""Run the fixed-graph MNIST trainable-encoder ablation."""

import argparse
import hashlib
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
from experiments.public_scaling.certification import hard_relations, make_matching
from experiments.snapshot_external_comparison.run import sources

from .engine import AGGREGATE, LOCAL, METHODS, ORACLE, SHUFFLED, train


OUTPUT = ROOT / 'outputs' / 'mnist_trainable_relations'
PHASES = ('private_seconds', 'teacher_seconds', 'wire_seconds', 'public_seconds')


def audit_group(group, cfg, edges, truth):
    if set(group) != set(METHODS):
        raise ValueError('Incomplete treatment matrix')
    reference = group[AGGREGATE]
    expected_rounds = list(range(1, cfg['rounds'] + 1))
    checkpoints = sorted(evaluation_rounds(cfg['rounds']))
    common = ('initial_encoder_sha256', 'initial_head_sha256', 'initial_decoder_sha256',
              'private_pseudo_sha256', 'provenance')
    for method, run in group.items():
        if any(run[key] != reference[key] for key in common):
            raise ValueError('A paired treatment started from different state or data')
        if run['evaluations'][0]['clients'] != reference['evaluations'][0]['clients']:
            raise ValueError('A paired treatment started with different predictions')
        if [row['round'] for row in run['rows']] != expected_rounds:
            raise ValueError('Wrong round sequence')
        if [point['round'] for point in run['evaluations']] != checkpoints:
            raise ValueError('Wrong evaluation schedule')
        if method != AGGREGATE and any(run['traffic'].values()):
            raise ValueError('Diagnostic or local branch used the wire')
        for row, ref in zip(run['rows'], reference['rows'], strict=True):
            for key in ('private_schedule_sha256', 'private_steps_per_client'):
                if row[key] != ref[key]:
                    raise ValueError('Private workload differs across treatments')
            if method != LOCAL and row['public_schedule_sha256'] != ref['public_schedule_sha256']:
                raise ValueError('Public samples differ across treatments')
    if not any(row['shuffled_positions_changed'] for row in group[SHUFFLED]['rows']):
        print('Warning: no vote positions were changed in this paired context.', flush=True)

    diagnostics = []
    n_clients = len(cfg['widths'])
    seed, partition = reference['case']['seed'], reference['case']['partition']
    for row in reference['rows']:
        bits = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(b), dtype=np.uint8),
                                       count=len(edges), bitorder='little') for b in row['teacher_bits']])
        votes = bits.sum(axis=0)
        if bits.shape != (n_clients, len(edges)) or not np.array_equal(votes, row['aggregate_counts']):
            raise ValueError('Recorded hard bits differ from the committed vote counts')
        for policy, positive in (('all_client_votes', bits.astype(bool)),
                                 ('majority_same', (votes > n_clients / 2)[None, :]),
                                 ('at_least_5_same', (votes >= 5)[None, :])):
            true_same = int(truth.sum()) * len(positive)
            predicted_same = int(positive.sum())
            true_positive = int(np.count_nonzero(positive & truth))
            diagnostics.append(dict(seed=seed, partition=partition, round=row['round'], policy=policy,
                                    total=int(positive.size), true_same=true_same, predicted_same=predicted_same,
                                    true_positive=true_positive,
                                    precision=true_positive / predicted_same if predicted_same else None,
                                    recall=true_positive / true_same if true_same else None))
    return diagnostics


def collect(output, groups, configurations):
    curves, pairs, diagnostics, costs = [], [], [], []
    for (seed, partition), (group, edges, truth) in groups.items():
        cfg = configurations[str(seed)]
        diagnostics.extend(audit_group(group, cfg, edges, truth))
        by_method = {}
        for method, run in group.items():
            costs.append(dict(**run['case'], **run['traffic'], setup_seconds=run['setup_seconds'],
                              **{phase: sum(row[phase] for row in run['rows']) for phase in PHASES},
                              wall_seconds=run['wall_seconds'],
                              shuffled_positions_changed=sum(r['shuffled_positions_changed'] for r in run['rows'])))
            eval_rows = {}
            training_seconds = 0.
            for point in run['evaluations']:
                rnd = point['round']
                start = max(eval_rows, default=0)
                training_seconds += sum(row[phase] for row in run['rows'][start:rnd] for phase in PHASES)
                fields = dict(**run['case'], round=rnd, training_seconds=training_seconds, **point['traffic'])
                for name in ('encoder', 'native'):
                    metrics = [client[name] for client in point['clients']]
                    for metric in ('acc', 'nmi', 'ari'):
                        fields[f'{name}_{metric}_pct'] = 100 * mean(m[metric] for m in metrics)
                    fields[f'{name}_worst_acc_pct'] = 100 * min(m['acc'] for m in metrics)
                    fields[f'{name}_single_cluster_clients'] = sum(m['occupied'] == 1 for m in metrics)
                    fields[f'{name}_worst_largest_cluster_pct'] = 100 * max(m['largest'] for m in metrics)
                curves.append(fields)
                eval_rows[rnd] = fields
            by_method[method] = eval_rows
        for comparison, method, baseline in (
            ('aggregate_minus_local', AGGREGATE, LOCAL),
            ('aggregate_minus_shuffled', AGGREGATE, SHUFFLED),
            ('oracle_minus_local', ORACLE, LOCAL),
            ('oracle_minus_aggregate', ORACLE, AGGREGATE),
        ):
            for rnd, values in by_method[method].items():
                other = by_method[baseline][rnd]
                pairs.append(dict(seed=seed, partition=partition, round=rnd, contrast=comparison,
                                  encoder_acc_delta_pp=values['encoder_acc_pct'] - other['encoder_acc_pct'],
                                  native_acc_delta_pp=values['native_acc_pct'] - other['native_acc_pct']))

    for name, rows in (('curves', curves), ('paired', pairs), ('vote_quality', diagnostics), ('costs', costs)):
        save_csv(output / f'{name}.csv', rows, list(rows[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=('full', 'smoke'), default='full')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    smoke = args.preset == 'smoke'
    output = (args.output or OUTPUT / f'results_{args.preset}').resolve()
    data_root = args.data_dir.resolve()
    if output.is_relative_to(data_root) or data_root.is_relative_to(output):
        parser.error('Use separate paths for inputs and results')
    configs = {str(seed): dict(config(seed, smoke), public_encoder_lr=.01) for seed in SEEDS}
    relevant = {'mnist_trainable_relations', 'mnist_cold_start', 'mnist_external_comparison',
                'external_pilot', 'public_scaling', 'public_budget', 'noniid_clustering',
                'quantity_heterogeneity', 'snapshot_external_comparison'}
    manifest = dict(preset=args.preset, data=None if smoke else str(data_root), configurations=configs,
                    methods=list(METHODS), partitions=list(PARTITIONS),
                    sources={k: v for k, v in sources().items() if Path(k).parts[1] in relevant},
                    torch=str(torch.__version__), numpy=np.__version__)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists() and (not args.resume or read(manifest_path) != manifest):
        parser.error('Use --resume with the same source and configuration, or select a new output')
    if not manifest_path.exists() and output.exists() and any(output.iterdir()):
        parser.error('Select an empty output directory')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = load_images(data_root, args.download, smoke)
    write(manifest_path, manifest)
    manifest_hash = sha(manifest_path)
    groups, receipts = {}, {}
    with threadpool_limits(1):
        for seed in SEEDS:
            cfg = configs[str(seed)]
            edges = make_matching(cfg['public_size'], seed)
            for partition in PARTITIONS:
                models, train_data, assessment, provenance = prepare(cfg, partition, data)
                public_labels = data[1].numpy()[provenance['ids']['public']]
                true_edges = hard_relations(public_labels, edges)
                test_labels = assessment['truth'].numpy()
                provenance.update(graph_sha256=hashlib.sha256(edges.astype('<u4').tobytes()).hexdigest(),
                                  public_labels_sha256=hashlib.sha256(public_labels.astype('<i8').tobytes()).hexdigest(),
                                  test_labels_sha256=hashlib.sha256(test_labels.astype('<i8').tobytes()).hexdigest())
                group = {}
                groups[seed, partition] = group, edges, true_edges
                for method in METHODS:
                    case = dict(seed=seed, partition=partition, method=method)
                    path = output / 'runs' / f'{seed}_{partition}_{method}.json'
                    receipt = path.with_suffix('.sha256.json')
                    expected = dict(case=case, provenance=provenance, manifest_sha256=manifest_hash)
                    if method == SHUFFLED:
                        expected['replay_sha256'] = receipts[f'{seed}_{partition}_{AGGREGATE}.json']
                    if args.resume and receipt.exists() and path.exists():
                        if read(receipt) != {'sha256': sha(path)}:
                            raise ValueError(f'Result digest mismatch: {path}')
                        run = read(path)
                        if any(run[key] != value for key, value in expected.items()):
                            raise ValueError(f'Result inputs changed: {path}')
                        print(f'Kept {path.name}', flush=True)
                    else:
                        started = time.perf_counter()
                        run = train(case, cfg, models, train_data, assessment, edges, evaluation_rounds(cfg['rounds']),
                                    replay=group[AGGREGATE]['rows'] if method == SHUFFLED else None,
                                    oracle=true_edges.astype(np.float64) if method == ORACLE else None)
                        run.update(expected, wall_seconds=time.perf_counter() - started)
                        write(path, run)
                        write(receipt, {'sha256': sha(path)})
                    group[method] = run
                    receipts[path.name] = sha(path)
    collect(output, groups, configs)
    write(output / 'completed.json', dict(manifest_sha256=manifest_hash, runs=receipts))
    print(f'Finished {len(receipts)} runs in {output}', flush=True)


if __name__ == '__main__':
    main()
