"""Paired ESD compression experiments on the existing MNIST partition."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import sys
import time

import numpy as np
import sklearn
import torch
from threadpoolctl import threadpool_limits

from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import config
from experiments.mnist_dense_teacher.run import serialize_array
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import ROOT, save_csv
from experiments.mnist_soft_teacher.run import configure_threads
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.anchored_report import HistoricalComparison, write_anchored_reports
from experiments.relation_research.pair_graph_teacher import PairGraphTeacher
from experiments.relation_research.dense_wire import DenseWire
from experiments.relation_research.qflesd_ablation import train_arm


PARTITION = 'dirichlet_0.1'
BASELINE = 'esd'
MODES = {
    'esd': (112, False),
    'self': (112, False),
    'lossless': (112, True),
    'lossless56': (56, True),
}
GRAPH_MODES = ('anchored', 'pairgraph_local')
MODES.update(dict.fromkeys(GRAPH_MODES, (112, True)))


def wire_bound(cfg, edges, mode, rounds):
    if mode == 'self':
        return 0
    width, _ = MODES[mode]
    public_size = cfg['public_size']
    rows = public_size // 2
    dense_payload = 2 * rows * width
    clients = len(cfg['widths'])
    protocol = ScoreProtocol(edges, public_size, cfg['classes'], tuple(cfg['widths']), 4)
    setup = protocol.traffic.snapshot()['total_bytes']
    protocol.exchange([np.zeros(len(edges), dtype=np.uint16) for _ in range(clients)])
    full_fixed_round = protocol.traffic.snapshot()['total_bytes'] - setup
    dense_round = (clients - 1) * (48 + dense_payload + public_size * cfg['classes'])
    if mode == 'anchored':
        dense_round += (clients - 1) * PairGraphTeacher().per_round_per_client_upper_bound(rows)
    return setup + rounds * (full_fixed_round + dense_round)


def run_case(task):
    seed, mode, rounds, data_dir, output, manifest_hash, historical = task
    started = time.perf_counter()
    path = output / 'runs' / f'{seed}_{mode}.json'
    receipt = path.with_suffix('.sha256.json')
    with threadpool_limits(1):
        cfg = dict(config(seed, False), public_encoder_lr=.1, rounds=rounds, max_bytes=120_000_000)
        dataset = load_images(data_dir, False, False)
        models, inputs, assessment, provenance = prepare(cfg, PARTITION, dataset)
        if historical is not None and (
            provenance['inputs_sha256'] != historical['inputs_sha256']
            or provenance['partition']['indices_sha256'] != historical['indices_sha256']
        ):
            raise ValueError(f'Seed {seed} data differs from the GitHub baseline')
        if path.exists() and receipt.exists():
            digest = sha(path)
            if read(receipt)['sha256'] != digest:
                raise ValueError(f'Run checksum mismatch: {path}')
            run = read(path)
            if run['manifest_sha256'] != manifest_hash or run['provenance'] != provenance:
                raise ValueError(f'Run manifest or data changed: {path}')
            print(f'{seed} {mode} resumed', flush=True)
            return run, digest
        print(f'{seed} {mode} started', flush=True)
        edges = make_matching(cfg['public_size'], seed)
        width, compressed = MODES[mode]
        wire = DenseWire() if compressed else serialize_array
        extra = PairGraphTeacher() if mode in GRAPH_MODES else None
        arm = 'qflesd_1e3_self' if mode == 'self' else 'qflesd_1e3_peers'
        full_bound = wire_bound(cfg, edges, mode, 300)
        if full_bound > cfg['max_bytes']:
            raise ValueError('300-round upper bound exceeds the communication budget')
        run = train_arm(arm, seed, PARTITION, cfg, models, inputs, assessment, edges,
                        dense_wire=wire, candidate_width=width, extra_pairs=extra,
                        extra_is_self=mode == 'pairgraph_local')
        bound = wire_bound(cfg, edges, mode, rounds)
        if run['traffic']['total_bytes'] > bound:
            raise ValueError('Communication exceeded the protocol upper bound')
        run.update(mode=mode, candidate_width=width,
                   provenance=provenance, manifest_sha256=manifest_hash, upper_bound_bytes=bound,
                   projected_300_round_upper_bound_bytes=full_bound,
                   auxiliary_bytes=extra.sent_bytes if extra else 0,
                   compressed_bytes_by_kind=wire.bytes_by_kind if compressed else None,
                   elapsed_seconds=time.perf_counter() - started)
        write(path, run)
        digest = sha(path)
        write(receipt, dict(sha256=digest))
        return run, digest


def report(output, results, reference=BASELINE):
    runs = {(run['case']['seed'], run['mode']): run for run, _ in results}
    rows = []
    for (seed, mode), run in sorted(runs.items()):
        ref = runs[(seed, reference)]
        if run['initial'] != ref['initial'] or run['provenance'] != ref['provenance']:
            raise ValueError('Initial parameters or data mismatch in a paired comparison')
        if [r['schedule'] for r in run['rows']] != [r['schedule'] for r in ref['rows']]:
            raise ValueError('Fixed-edge schedules differ across paired arms')
        for point, ref_point in zip(run['evaluations'], ref['evaluations'], strict=True):
            if point['round'] != ref_point['round']:
                raise ValueError('Evaluation checkpoints differ across paired arms')
            metrics = [client['encoder'] for client in point['clients']]
            ref_metrics = [client['encoder'] for client in ref_point['clients']]
            if {mode, reference} == {'esd', 'lossless'} and point['clients'] != ref_point['clients']:
                raise ValueError('Lossless wire changed a paired evaluation')
            acc, ref_acc = [mean(m['acc'] for m in group) for group in (metrics, ref_metrics)]
            worst, ref_worst = [min(m['acc'] for m in group) for group in (metrics, ref_metrics)]
            used, ref_used = [p['traffic']['total_bytes'] for p in (point, ref_point)]
            ref_field = 'esd_bytes' if reference == BASELINE else 'reference_bytes'
            rows.append(dict(seed=seed, mode=mode, round=point['round'], bytes=used, **{ref_field: ref_used},
                             bytes_saved_pct=100 * (1 - used / ref_used) if ref_used else None,
                             acc_pct=acc * 100, acc_delta_pp=(acc - ref_acc) * 100,
                             worst_pct=worst * 100, worst_delta_pp=(worst - ref_worst) * 100,
                             nmi=mean(x['nmi'] for x in metrics), ari=mean(x['ari'] for x in metrics)))
    save_csv(output / 'paired.csv', rows, tuple(rows[0]))
    checksums = {f"{r['case']['seed']}_{r['mode']}.json": digest for r, digest in results}
    write(output / 'completed.json', dict(runs=checksums, paired_csv_sha256=sha(output / 'paired.csv')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--allow-full', action='store_true', help='Allow the 300-round confirmation run')
    parser.add_argument('--resume', action='store_true', help='Reuse verified trajectories from this output')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--modes', default='esd,self,lossless,lossless56')
    parser.add_argument('--reference', default=BASELINE, choices=(BASELINE, 'lossless', 'anchored'))
    parser.add_argument('--github-baseline', type=Path,
                        help='Archived GitHub CSVs and run fingerprints for anchored-only comparison')
    args = parser.parse_args()
    seeds = tuple(dict.fromkeys(map(int, args.seeds.split(','))))
    modes = tuple(dict.fromkeys(args.modes.split(',')))
    if args.reference not in modes or set(modes) - MODES.keys():
        parser.error(f'--modes must contain {args.reference} and use names from {", ".join(MODES)}')
    if args.jobs < 1 or not (1 <= args.rounds <= 100 or args.rounds == 300 and args.allow_full):
        parser.error('Use 1–100 rounds, or specify --allow-full for 300 rounds, and positive --jobs')
    if not (args.data_dir / 'MNIST' / 'raw').is_dir():
        parser.error('--data-dir must be the directory containing MNIST/raw')
    if args.github_baseline and (modes != ('anchored',) or args.rounds != 300):
        parser.error('--github-baseline requires an anchored-only, 300-round run')
    historical = HistoricalComparison(args.github_baseline) if args.github_baseline else None
    if historical is not None and not set(seeds).intersection(historical.manifest['seeds']):
        parser.error('--github-baseline requires at least one shared seed')
    args.output.mkdir(parents=True, exist_ok=True)
    source_paths = (Path(__file__), Path(__file__).with_name('anchored_report.py'),
                    Path(__file__).with_name('dense_wire.py'),
                    Path(__file__).with_name('pair_graph_teacher.py'),
                    Path(__file__).with_name('qflesd_ablation.py'),
                    ROOT / 'experiments/mnist_dense_teacher/run.py')
    manifest = dict(rounds=args.rounds, partition=PARTITION, seeds=list(seeds), modes=list(modes),
                    reference=args.reference,
                    data_dir=str(args.data_dir.resolve()), python=sys.version,
                    versions=dict(numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__),
                    source_sha256={p.name: sha(p) for p in source_paths})
    if historical is not None:
        manifest['github_baseline'] = historical.manifest
    manifest_path = args.output / 'manifest.json'
    if any(args.output.iterdir()):
        if not args.resume or not manifest_path.is_file() or read(manifest_path) != manifest:
            parser.error('Use an empty --output or --resume with the original configuration and source')
    else:
        write(manifest_path, manifest)
    (args.output / 'runs').mkdir(exist_ok=True)
    manifest_hash = sha(manifest_path)
    tasks = [(seed, mode, args.rounds, args.data_dir, args.output, manifest_hash,
              historical.fingerprints.get(str(seed)) if historical is not None else None)
             for seed in seeds for mode in modes]
    if args.jobs == 1:
        configure_threads()
        results = list(map(run_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks)), initializer=configure_threads) as pool:
            results = list(pool.map(run_case, tasks))
    if modes == ('anchored',):
        write_anchored_reports(args.output, results, historical)
    else:
        report(args.output, results, args.reference)
    print(f'Completed {len(results)} trajectories in {args.output}', flush=True)


if __name__ == '__main__':
    main()
