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

from experiments.external_pilot.prepare import sha, write
from experiments.mnist_cold_start.run import config
from experiments.mnist_dense_teacher.run import serialize_array
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import ROOT, save_csv
from experiments.mnist_soft_teacher.run import configure_threads
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.dense_wire import DenseWire
from experiments.relation_research.qflesd_ablation import train_arm


PARTITION = 'dirichlet_0.1'
BASELINE = 'esd'
MODES = {
    'esd': (112, False, False, 1),
    'self': (112, False, False, 1),
    'lossless': (112, True, False, 1),
    'packed4': (112, True, True, 1),
    'lossless56': (56, True, False, 1),
    'alternate': (112, True, False, 2),
}


def wire_bound(cfg, edges, mode, rounds):
    if mode == 'self':
        return 0
    width, _, packed, interval = MODES[mode]
    public_size = cfg['public_size']
    rows = public_size // 2
    elements = rows * width
    dense_payload = 2 * elements if not packed else 2 * ((elements + 1) // 2) + 2 * rows
    clients = len(cfg['widths'])
    protocol = ScoreProtocol(edges, public_size, cfg['classes'], tuple(cfg['widths']), 4)
    setup = protocol.traffic.snapshot()['total_bytes']
    protocol.exchange([np.zeros(len(edges), dtype=np.uint16) for _ in range(clients)])
    full_fixed_round = protocol.traffic.snapshot()['total_bytes'] - setup
    dense_round = (clients - 1) * (48 + dense_payload + public_size * cfg['classes'])
    dense_rounds = (rounds + interval - 1) // interval
    return setup + rounds * full_fixed_round + dense_rounds * dense_round


def run_case(task):
    seed, mode, rounds, data_dir, output = task
    print(f'{seed} {mode} started', flush=True)
    started = time.perf_counter()
    with threadpool_limits(1):
        cfg = dict(config(seed, False), public_encoder_lr=.1, rounds=rounds, max_bytes=120_000_000)
        dataset = load_images(data_dir, False, False)
        models, inputs, assessment, provenance = prepare(cfg, PARTITION, dataset)
        edges = make_matching(cfg['public_size'], seed)
        width, compressed, packed, interval = MODES[mode]
        wire = DenseWire(packed=packed) if compressed else serialize_array
        arm = 'qflesd_1e3_self' if mode == 'self' else 'qflesd_1e3_peers'
        run = train_arm(arm, seed, PARTITION, cfg, models, inputs, assessment, edges,
                        dense_wire=wire, candidate_width=width, dense_share_every=interval)
        bound = wire_bound(cfg, edges, mode, rounds)
        if run['traffic']['total_bytes'] > bound:
            raise ValueError('Communication exceeded the protocol upper bound')
        run.update(mode=mode, candidate_width=width, dense_share_every=interval,
                   provenance=provenance, upper_bound_bytes=bound,
                   projected_300_round_upper_bound_bytes=wire_bound(cfg, edges, mode, 300),
                   compressed_bytes_by_kind=wire.bytes_by_kind if compressed else None,
                   elapsed_seconds=time.perf_counter() - started)
        path = output / 'runs' / f'{seed}_{mode}.json'
        write(path, run)
        return run, sha(path)


def report(output, results):
    runs = {(run['case']['seed'], run['mode']): run for run, _ in results}
    rows = []
    for (seed, mode), run in sorted(runs.items()):
        ref = runs[(seed, BASELINE)]
        if run['initial'] != ref['initial'] or run['provenance'] != ref['provenance']:
            raise ValueError('Initial parameters or data mismatch in a paired comparison')
        if [r['schedule'] for r in run['rows']] != [r['schedule'] for r in ref['rows']]:
            raise ValueError('Fixed-edge schedules differ across paired arms')
        for point, ref_point in zip(run['evaluations'], ref['evaluations'], strict=True):
            metrics = [client['encoder'] for client in point['clients']]
            ref_metrics = [client['encoder'] for client in ref_point['clients']]
            if mode == 'lossless' and point['clients'] != ref_point['clients']:
                raise ValueError('Lossless wire changed a paired evaluation')
            acc, ref_acc = [mean(m['acc'] for m in group) for group in (metrics, ref_metrics)]
            worst, ref_worst = [min(m['acc'] for m in group) for group in (metrics, ref_metrics)]
            used, ref_used = [p['traffic']['total_bytes'] for p in (point, ref_point)]
            rows.append(dict(seed=seed, mode=mode, round=point['round'], bytes=used, esd_bytes=ref_used,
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
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--modes', default='esd,self,lossless,packed4,lossless56')
    args = parser.parse_args()
    seeds = tuple(dict.fromkeys(map(int, args.seeds.split(','))))
    modes = tuple(dict.fromkeys(args.modes.split(',')))
    if BASELINE not in modes or set(modes) - MODES.keys():
        parser.error(f'--modes must contain esd and use names from {", ".join(MODES)}')
    if args.jobs < 1 or not (1 <= args.rounds <= 100 or args.rounds == 300 and args.allow_full):
        parser.error('Use 1–100 rounds, or specify --allow-full for 300 rounds, and positive --jobs')
    if not (args.data_dir / 'MNIST' / 'raw').is_dir():
        parser.error('--data-dir must be the directory containing MNIST/raw')
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error('--output must be empty')
    (args.output / 'runs').mkdir()
    source_paths = (Path(__file__), Path(__file__).with_name('dense_wire.py'),
                    Path(__file__).with_name('qflesd_ablation.py'),
                    ROOT / 'experiments/mnist_dense_teacher/run.py')
    write(args.output / 'manifest.json', dict(rounds=args.rounds, partition=PARTITION,
          seeds=seeds, modes=modes, data_dir=str(args.data_dir.resolve()), python=sys.version,
          versions=dict(numpy=np.__version__, sklearn=sklearn.__version__, torch=torch.__version__),
          source_sha256={p.name: sha(p) for p in source_paths}))
    tasks = [(seed, mode, args.rounds, args.data_dir, args.output) for seed in seeds for mode in modes]
    if args.jobs == 1:
        configure_threads()
        results = list(map(run_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(tasks)), initializer=configure_threads) as pool:
            results = list(pool.map(run_case, tasks))
    report(args.output, results)


if __name__ == '__main__':
    main()
