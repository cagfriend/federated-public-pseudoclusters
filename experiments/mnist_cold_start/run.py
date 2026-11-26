"""Run or inspect the paired MNIST cold-start experiment."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.external_pilot.common import model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT as MNIST_OUTPUT, ROOT, configuration, save_csv
from experiments.snapshot_external_comparison.run import sources

from .engine import (AGGREGATE, LOCAL, PUBLIC_ONLY, SELF, SHUFFLED, encoder_scores, native_scores,
                     prepare_branches, train_branch, warm_two_batches)


OUTPUT = ROOT / 'outputs' / 'mnist_cold_start'
SEEDS = (1501, 1502)
PARTITIONS = ('iid', 'dirichlet_0.1')
STARTS = {'random': 0, 'ae_2_batches': 2}
MAIN_METHODS = (LOCAL, SELF, AGGREGATE, SHUFFLED)


def config(seed, smoke):
    cfg = configuration(seed, smoke)
    cfg.update(ae_epochs=0, public_size=512, rounds=5 if smoke else 300,
               ae_batch_size=8 if smoke else cfg['local_batch'])
    return cfg


def evaluation_rounds(rounds):
    return {rnd for rnd in {0, 1, 5, 10, rounds, *range(20, rounds + 1, 10)} if rnd <= rounds}


def methods(start):
    return MAIN_METHODS + ((PUBLIC_ONLY,) if start == 'random' else ())


def quality(clients):
    return dict(native_acc_pct=100 * mean(c['acc'] for c in clients),
                worst_client_acc_pct=100 * min(c['acc'] for c in clients),
                min_occupied=min(c['occupied'] for c in clients),
                single_cluster_clients=sum(c['occupied'] == 1 for c in clients),
                worst_largest_cluster_pct=100 * max(c['largest'] for c in clients))


def initial_summary(case, template, features, truth, classes):
    native = native_scores(template.heads, features, truth, classes)
    encoder = encoder_scores(template.centers, features, truth, classes)
    return dict(**case, **quality(native), encoder_kmeans_acc_pct=100 * mean(c['acc'] for c in encoder),
                initial_head_sha256=template.state_digest(), initial_encoder_sha256=model_digest(template.models))


def collect(out, records, last_round):
    curves, pairs, grouped = [], [], {}
    curve_fields = ('seed', 'partition', 'start', 'method', 'round', 'native_acc_pct', 'native_acc_gain_pp',
                    'worst_client_acc_pct', 'min_occupied', 'single_cluster_clients', 'worst_largest_cluster_pct',
                    'up_bytes', 'down_bytes', 'total_bytes', 'teacher_positive_pct', 'shuffled_values_changed')
    pair_fields = ('seed', 'partition', 'start', 'round', 'baseline', 'aggregate_acc_pct', 'baseline_acc_pct',
                   'aggregate_minus_baseline_pp', 'aggregate_bytes', 'baseline_bytes', 'aggregate_extra_bytes')

    for run in records:
        case = run['case']
        if [e['round'] for e in run['evaluations']] != sorted(evaluation_rounds(last_round)):
            raise ValueError('Evaluation round list does not match the design')
        start_acc = quality(run['evaluations'][0]['clients'])['native_acc_pct']
        group = grouped.setdefault((case['seed'], case['partition'], case['start']), {})
        group[case['method']] = run, {}
        for point in run['evaluations']:
            rnd = point['round']
            row = run['rows'][rnd-1] if rnd else {}
            teacher = row.get('teacher_positive_by_client')
            q = quality(point['clients'])
            line = dict(**case, round=rnd, **q, native_acc_gain_pp=q['native_acc_pct'] - start_acc,
                        up_bytes=point['traffic']['up_bytes'], down_bytes=point['traffic']['down_bytes'],
                        total_bytes=point['traffic']['total_bytes'],
                        teacher_positive_pct=100 * mean(teacher) if teacher else None,
                        shuffled_values_changed=row.get('shuffled_values_changed'))
            curves.append(line)
            group[case['method']][1][rnd] = line

    for (seed, part, start), group in grouped.items():
        reference, checkpoints = group[AGGREGATE]
        if set(group) != set(methods(start)):
            raise ValueError('The treatment matrix is incomplete')
        for baseline, (run, comparison) in group.items():
            common_keys = ('initial_head_sha256', 'initial_encoder_sha256', 'inputs_sha256')
            if any(run[k] != reference[k] for k in common_keys):
                raise ValueError('The methods did not share the same starting point')
            if run['evaluations'][0]['clients'] != reference['evaluations'][0]['clients']:
                raise ValueError('The methods had different initial predictions')
            if baseline != PUBLIC_ONLY and run['training_pseudo_sha256'] != reference['training_pseudo_sha256']:
                raise ValueError('Private targets differ across paired branches')
            if baseline != LOCAL and any(a['student_schedule_sha256'] != b['student_schedule_sha256']
                                         for a, b in zip(reference['rows'], run['rows'], strict=True)):
                raise ValueError('Public student schedules differ across paired branches')
            if baseline == AGGREGATE:
                continue
            for rnd, ours in checkpoints.items():
                other = comparison[rnd]
                pairs.append(dict(seed=seed, partition=part, start=start, round=rnd, baseline=baseline,
                                  aggregate_acc_pct=ours['native_acc_pct'], baseline_acc_pct=other['native_acc_pct'],
                                  aggregate_minus_baseline_pp=ours['native_acc_pct']-other['native_acc_pct'],
                                  aggregate_bytes=ours['total_bytes'], baseline_bytes=other['total_bytes'],
                                  aggregate_extra_bytes=ours['total_bytes']-other['total_bytes']))

    save_csv(out / 'curves.csv', curves, curve_fields)
    save_csv(out / 'paired.csv', pairs, pair_fields)
    save_csv(out / 'checkpoints.csv', [r for r in curves if r['round'] in {0, 1, 5, 10, 200, last_round}], curve_fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=('full', 'initial', 'smoke'), default='full')
    parser.add_argument('--data-dir', type=Path, default=MNIST_OUTPUT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    smoke = args.preset == 'smoke'
    initial_only = args.preset == 'initial'
    out = (args.output or OUTPUT / f'results_{args.preset}').resolve()
    data_root = args.data_dir.resolve()
    if out.is_relative_to(data_root) or data_root.is_relative_to(out):
        parser.error('Use separate paths for inputs and results')
    manifest_path = out / 'manifest.json'
    configs = {str(seed): config(seed, smoke) for seed in SEEDS}
    planned = 0 if initial_only else len(SEEDS)*len(PARTITIONS)*sum(len(methods(start)) for start in STARTS)
    manifest = dict(preset=args.preset, dataset=None if smoke else str(data_root), configs=configs, starts=STARTS,
                    partitions=list(PARTITIONS), methods={k: list(methods(k)) for k in STARTS}, planned=planned,
                    source={key: value for key, value in sources().items() if Path(key).parts[1] in {
                        'mnist_cold_start', 'mnist_external_comparison', 'external_pilot', 'private_prior',
                        'private_workload', 'private_corrected_guard', 'early_cluster_guard', 'public_scaling',
                        'public_budget', 'quantity_heterogeneity', 'noniid_clustering', 'snapshot_external_comparison'}},
                    torch=str(torch.__version__), numpy=np.__version__)
    if manifest_path.exists() and (not args.resume or read(manifest_path) != manifest):
        parser.error('Use --resume with the same code, configuration and inputs, or choose a fresh output path')
    if not manifest_path.exists() and out.exists() and any(out.iterdir()):
        parser.error('The new output directory must be empty')

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = load_images(data_root, args.download, smoke)
    write(manifest_path, manifest)
    manifest_hash = sha(manifest_path)
    all_runs, init_rows, receipts = [], [], {}

    with threadpool_limits(1):
        for seed in SEEDS:
            cfg = configs[str(seed)]
            for partition in PARTITIONS:
                models, train, assessment, provenance = prepare(cfg, partition, dataset)
                truth = assessment['truth'].numpy()
                for start, ae_steps in STARTS.items():
                    prepared = warm_two_batches(cfg, models, train['private'], cfg['ae_batch_size']) if ae_steps else models
                    template, features, pseudo_digest = prepare_branches(cfg, prepared, train, assessment['test'])
                    context = dict(seed=seed, partition=partition, start=start)
                    init = initial_summary(context, template, features, truth, cfg['classes'])
                    init_rows.append(init)
                    print(f'{seed} {partition} {start}: round 0 native ACC={init["native_acc_pct"]:.2f}%', flush=True)
                    for method in (() if initial_only else methods(start)):
                        case = dict(**context, method=method)
                        name = f'{seed}_{partition}_{start}_{method}.json'
                        path = out / 'runs' / name
                        receipt = path.with_suffix('.sha256.json')
                        used_pseudo = None if method == PUBLIC_ONLY else pseudo_digest
                        expected = dict(case=case, inputs_sha256=provenance['inputs_sha256'],
                                        training_pseudo_sha256=used_pseudo, manifest_sha256=manifest_hash,
                                        initial_head_sha256=init['initial_head_sha256'],
                                        initial_encoder_sha256=init['initial_encoder_sha256'])
                        if receipt.exists():
                            if sha(path) != read(receipt)['sha256']:
                                raise ValueError(f'Run checksum mismatch: {path}')
                            run = read(path)
                            if any(run[k] != v for k, v in expected.items()):
                                raise ValueError(f'Run provenance mismatch: {path}')
                        else:
                            run = train_branch(case, cfg, template, features, truth, train['public'],
                                               evaluation_rounds(cfg['rounds']))
                            if any(run[k] != expected[k] for k in ('case', 'initial_head_sha256', 'initial_encoder_sha256')):
                                raise ValueError(f'Unexpected starting point: {case}')
                            run.update(inputs_sha256=provenance['inputs_sha256'], training_pseudo_sha256=used_pseudo,
                                       manifest_sha256=manifest_hash, provenance=provenance)
                            write(path, run)
                            write(receipt, dict(sha256=sha(path)))
                        all_runs.append(run)
                        receipts[name] = sha(path)
                        print(f'[{len(all_runs)}/{planned}] {name}', flush=True)

    save_csv(out / 'initial.csv', init_rows, tuple(init_rows[0]))
    if not initial_only:
        collect(out, all_runs, cfg['rounds'])
    write(out / 'completed.json', dict(completed=len(all_runs), planned=planned, starts_checked=len(init_rows), runs=receipts))
    print(f'Finished: {out}', flush=True)


if __name__ == '__main__':
    main()
