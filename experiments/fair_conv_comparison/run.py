"""Run fair-local heterogeneous Conv autoencoder comparison (Self vs Ours vs Hetero-SSFL vs FedMKD)."""

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT_DIR = Path(__file__).resolve().parents[2]
SIBLING_DATA = ROOT_DIR.parent / 'self-ablation' / 'data'
DEFAULT_DATA = SIBLING_DATA if (SIBLING_DATA / 'MNIST' / 'raw').is_dir() else (ROOT_DIR / 'data')
DEFAULT_OUTPUT = ROOT_DIR / 'outputs' / 'fair_conv_comparison'

from experiments.external_pilot.prepare import read, sha, write  # noqa: E402
from experiments.fair_mlp_comparison.run import (  # noqa: E402
    build_config as _base_build_config,
    save_reports,
    source_fingerprints as _base_source_fingerprints,
)


def source_fingerprints():
    out = dict(_base_source_fingerprints())
    self_path = Path(__file__).resolve()
    if self_path.is_relative_to(ROOT_DIR):
        out[self_path.relative_to(ROOT_DIR).as_posix()] = sha(self_path)
    return out
from experiments.mnist_external_comparison.data import load_images, prepare as prepare_split  # noqa: E402
from experiments.mnist_soft_teacher.run import configure_threads  # noqa: E402
from experiments.public_consensus_kmeans import consensus_study as cs  # noqa: E402
from experiments.public_scaling.certification import make_matching  # noqa: E402

from .local_trainer import warm_shared_conv_models  # noqa: E402
from .methods import METHODS, train_case  # noqa: E402
from .models import CONV_ARCHS, DEFAULT_ARCH  # noqa: E402


def build_config(
    seed: int,
    rounds: int,
    smoke: bool,
    *,
    arch: str = DEFAULT_ARCH,
    ae_epochs: int = 5,
    w_pos: float = 0.4,
    w_rep: float = 0.1,
    mask_prob: float = 0.2,
    ours_public_lr: float = 1e-3,
    ext_public_lr: float = 1e-3,
    rotation_period: int = 10,
    global_period: int = 5,
    anchor_weight: float = cs.ADAPTIVE_ANCHOR_WEIGHT,
    coverage_threshold: float = cs.COVERAGE_THRESHOLD,
):
    """Build experiment configuration tuned for the Conv backbone (default ours_public_lr=1e-3)."""
    if arch not in CONV_ARCHS:
        raise ValueError(f'Unknown Conv arch: {arch!r}')
    cfg = _base_build_config(
        seed,
        rounds,
        smoke,
        ae_epochs=ae_epochs,
        w_pos=w_pos,
        w_rep=w_rep,
        mask_prob=mask_prob,
        ours_public_lr=ours_public_lr,
        ext_public_lr=ext_public_lr,
        rotation_period=rotation_period,
        global_period=global_period,
        anchor_weight=anchor_weight,
        coverage_threshold=coverage_threshold,
    )
    cfg['arch'] = arch
    return cfg


def worker(task):
    (seed, partition, method, data_dir, out, params, manifest_sha, resume) = task
    with threadpool_limits(1):
        cfg = build_config(
            seed,
            params['rounds'],
            params['smoke'],
            arch=params['arch'],
            ae_epochs=params['ae_epochs'],
            w_pos=params['w_pos'],
            w_rep=params['w_rep'],
            mask_prob=params['mask_prob'],
            ours_public_lr=params['ours_public_lr'],
            ext_public_lr=params['ext_public_lr'],
            rotation_period=params['rotation_period'],
            global_period=params['global_period'],
            anchor_weight=params['anchor_weight'],
            coverage_threshold=params['coverage_threshold'],
        )
        dataset = load_images(data_dir, False, params['smoke'])
        _, inputs, assessment, provenance = prepare_split(dict(cfg, ae_epochs=0), partition, dataset)
        public_truth = dataset[1][provenance['ids']['public']].numpy()

        path = out / 'runs' / f'{seed}_{partition}_{method}.json'
        receipt = path.with_suffix('.sha256.json')
        if resume and path.exists() and receipt.exists():
            if read(receipt)['sha256'] != sha(path):
                raise ValueError(f'Run checksum mismatch: {path}')
            run = read(path)
            if run['manifest_sha256'] != manifest_sha or run['provenance'] != provenance:
                raise ValueError(f'Run provenance mismatch: {path}')
            return run

        initial_models, initial_decoders, top_ks, warm_digests = warm_shared_conv_models(
            cfg, inputs['private'], arch=params['arch'],
        )
        edges = make_matching(cfg['public_size'], seed)
        started = time.perf_counter()
        run = train_case(
            method,
            seed,
            partition,
            cfg,
            initial_models,
            initial_decoders,
            top_ks,
            inputs,
            assessment,
            edges,
            public_truth,
            arch=params['arch'],
        )
        run['warm_digests'] = warm_digests
        run.update(
            config=cfg,
            arch=params['arch'],
            method=method,
            seed=seed,
            partition=partition,
            provenance=provenance,
            manifest_sha256=manifest_sha,
            seconds=time.perf_counter() - started,
            final_encoder_sha256=run.pop('final_encoder'),
        )
        write(path, run)
        write(receipt, dict(sha256=sha(path)))
        return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT / 'results_50')
    p.add_argument('--arch', default=DEFAULT_ARCH, choices=tuple(CONV_ARCHS))
    p.add_argument('--rounds', type=int, default=50)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--ae-epochs', type=int, default=5)
    p.add_argument('--w-pos', type=float, default=0.4)
    p.add_argument('--w-rep', type=float, default=0.1)
    p.add_argument('--mask-prob', type=float, default=0.2)
    p.add_argument('--ours-public-lr', type=float, default=1e-3)
    p.add_argument('--ext-public-lr', type=float, default=1e-3)
    p.add_argument('--rotation-period', type=int, default=10)
    p.add_argument('--global-period', type=int, default=5)
    p.add_argument('--anchor-weight', type=float, default=cs.ADAPTIVE_ANCHOR_WEIGHT)
    p.add_argument('--coverage-threshold', type=float, default=cs.COVERAGE_THRESHOLD)
    p.add_argument('--seeds', default='1501,1502')
    p.add_argument('--partitions', default='iid,dirichlet_0.1')
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()

    if min(a.rounds, a.jobs, a.rotation_period, a.global_period) < 1 or a.ae_epochs < 0:
        p.error('Invalid numeric options')
    if a.synthetic and a.rounds > 10:
        p.error('Synthetic smoke is limited to 10 rounds')

    seeds = [int(s) for s in a.seeds.split(',')]
    parts = a.partitions.split(',')
    methods = tuple(a.methods.split(','))
    if any(x not in ('iid', 'dirichlet_0.1') for x in parts) or any(m not in METHODS for m in methods):
        p.error('Unsupported partition or method')
    if len(set(seeds)) != len(seeds) or len(set(parts)) != len(parts) or len(set(methods)) != len(methods):
        p.error('Duplicate seeds, partitions, or methods')

    out, data_dir = a.output.resolve(), a.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out):
        p.error('Data/output overlap')
    if not a.synthetic and not (data_dir / 'MNIST/raw').is_dir():
        p.error(f'MNIST/raw not found under {data_dir}')

    params = dict(
        arch=a.arch,
        rounds=a.rounds,
        smoke=a.synthetic,
        ae_epochs=a.ae_epochs,
        w_pos=a.w_pos,
        w_rep=a.w_rep,
        mask_prob=a.mask_prob,
        ours_public_lr=a.ours_public_lr,
        ext_public_lr=a.ext_public_lr,
        rotation_period=a.rotation_period,
        global_period=a.global_period,
        anchor_weight=a.anchor_weight,
        coverage_threshold=a.coverage_threshold,
    )
    manifest = dict(
        **params,
        seeds=seeds,
        partitions=parts,
        methods=list(methods),
        data_dir=None if a.synthetic else str(data_dir),
        sources=source_fingerprints(),
        versions=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__),
    )
    marker = out / 'manifest.json'
    if marker.exists():
        if not a.resume or read(marker) != json.loads(json.dumps(manifest)):
            p.error('Resume requires exact manifest match')
    else:
        if out.exists() and any(out.iterdir()):
            p.error('Fresh empty output required')
        write(marker, manifest)

    tasks = [
        (s, part, m, data_dir, out, params, sha(marker), a.resume)
        for s, part, m in itertools.product(seeds, parts, methods)
    ]
    if a.jobs == 1 or len(tasks) == 1:
        configure_threads()
        runs = [worker(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(a.jobs, len(tasks)), initializer=configure_threads) as pool:
            runs = list(pool.map(worker, tasks))
    save_reports(out, runs)
    print(f'Completed fair Conv ({a.arch}) comparison:', out, flush=True)


if __name__ == '__main__':
    main()
