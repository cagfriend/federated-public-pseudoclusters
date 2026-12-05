"""Run fair-local comparison (Self vs Ours vs Hetero-SSFL vs FedMKD) on MNIST."""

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
DEFAULT_OUTPUT = ROOT_DIR / 'outputs' / 'fair_mlp_comparison'

from experiments.external_pilot.prepare import read, sha, write  # noqa: E402
from experiments.mnist_cold_start.run import config as cold_config  # noqa: E402
from experiments.mnist_external_comparison.data import load_images, prepare as prepare_split  # noqa: E402
from experiments.mnist_external_comparison.run import save_csv  # noqa: E402
from experiments.mnist_soft_teacher.run import configure_threads  # noqa: E402
from experiments.public_consensus_kmeans import consensus_study as cs  # noqa: E402
from experiments.public_scaling.certification import make_matching  # noqa: E402

from .local_trainer import warm_shared_models  # noqa: E402
from .methods import (  # noqa: E402
    ADAPTIVE_V2_METHOD,
    ANCHORED_METHOD,
    FEDMKD_METHOD,
    HETERO_METHOD,
    METHODS,
    SELF_METHOD,
    train_case,
)


def build_config(
    seed: int,
    rounds: int,
    smoke: bool,
    *,
    ae_epochs: int = 5,
    w_pos: float = 0.4,
    w_rep: float = 0.1,
    mask_prob: float = 0.2,
    ours_public_lr: float = 3e-4,
    ext_public_lr: float = 1e-3,
    rotation_period: int = 10,
    global_period: int = 5,
    anchor_weight: float = cs.ADAPTIVE_ANCHOR_WEIGHT,
    coverage_threshold: float = cs.COVERAGE_THRESHOLD,
):
    cfg = dict(
        cold_config(seed, smoke),
        rounds=rounds,
        ae_epochs=ae_epochs,
        ae_lr=1e-3,
        ours_public_lr=ours_public_lr,
        ext_public_lr=ext_public_lr,
        ext_public_batch=64 if smoke else 128,
        w_pos=w_pos,
        w_rep=w_rep,
        mask_prob=mask_prob,
        knn_k=5,
        rotation_period=rotation_period,
        global_period=global_period,
        anchor_weight=anchor_weight,
        coverage_threshold=coverage_threshold,
    )
    return cfg


def source_fingerprints():
    files = {Path(__file__).resolve()}
    for name, module in list(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if path and name.startswith('experiments.'):
            candidate = Path(path).resolve()
            if candidate.suffix == '.py' and candidate.is_file():
                files.add(candidate)
    out = {}
    for path in sorted(files):
        if path.is_relative_to(ROOT_DIR):
            out[path.relative_to(ROOT_DIR).as_posix()] = sha(path)
    return out


def worker(task):
    (seed, partition, method, data_dir, out, params, manifest_sha, resume) = task
    with threadpool_limits(1):
        cfg = build_config(
            seed, params['rounds'], params['smoke'],
            ae_epochs=params['ae_epochs'], w_pos=params['w_pos'], w_rep=params['w_rep'],
            mask_prob=params['mask_prob'], ours_public_lr=params['ours_public_lr'],
            ext_public_lr=params['ext_public_lr'], rotation_period=params['rotation_period'],
            global_period=params['global_period'], anchor_weight=params['anchor_weight'],
            coverage_threshold=params['coverage_threshold'],
        )
        dataset = load_images(data_dir, False, params['smoke'])
        # Use prepare_split solely for identical deterministic splits/provenance; replace models via warm_shared_models.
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

        initial_models, initial_decoders, top_ks, warm_digests = warm_shared_models(cfg, inputs['private'])
        edges = make_matching(cfg['public_size'], seed)
        started = time.perf_counter()
        run = train_case(
            method, seed, partition, cfg,
            initial_models, initial_decoders, top_ks,
            inputs, assessment, edges, public_truth,
        )
        run['warm_digests'] = warm_digests
        run.update(
            config=cfg,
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


def save_reports(out: Path, runs: list[dict]):
    curves, summary, paired, per_client, diag_rows, choices = [], [], [], [], [], []
    by_context = {}

    for run in runs:
        ctx = dict(seed=run['seed'], partition=run['partition'], method=run['method'])
        by_context.setdefault((run['seed'], run['partition']), {})[run['method']] = run
        choices.extend(dict(**ctx, **row) for row in run.get('center_choices', []))
        for row in run['telemetry']:
            diag_rows.append(dict(**ctx, **row))

        for ev in run['evaluations']:
            enc = [c['encoder'] for c in ev['clients']]
            nt = [n for n in run['node_traffic'] if n['round'] == ev['round']]
            diag = ev['public_diag'] or {}
            curves.append(dict(
                **ctx,
                round=ev['round'],
                bytes=ev['traffic']['total_bytes'],
                up_bytes=ev['traffic']['up_bytes'],
                down_bytes=ev['traffic']['down_bytes'],
                peak_node_cumulative_bytes=max(n['cumulative_total_bytes'] for n in nt) if nt else 0,
                peak_node_round_bytes=max(n['peak_round_total_bytes'] for n in nt) if nt else 0,
                encoder_acc_pct=100.0 * float(np.mean([c['acc'] for c in enc])),
                worst_acc_pct=100.0 * min(c['acc'] for c in enc),
                nmi=float(np.mean([c['nmi'] for c in enc])),
                ari=float(np.mean([c['ari'] for c in enc])),
                public_co_top_prec=diag.get('public_co_top_prec'),
                public_co_gap=diag.get('public_co_gap'),
                consensus_pub_acc=diag.get('consensus_pub_acc'),
                consensus_pub_ari=diag.get('consensus_pub_ari'),
            ))
            for c in ev['clients']:
                per_client.append(dict(
                    **ctx,
                    round=ev['round'],
                    client=c['client'],
                    acc_pct=100.0 * c['encoder']['acc'],
                    nmi=c['encoder']['nmi'],
                    ari=c['encoder']['ari'],
                ))

        last = curves[-1]
        summary.append(dict(
            **ctx,
            round=last['round'],
            acc_pct=last['encoder_acc_pct'],
            worst_acc_pct=last['worst_acc_pct'],
            nmi=last['nmi'],
            ari=last['ari'],
            bytes=last['bytes'],
            peak_node_cumulative_bytes=run['peak_node_cumulative_bytes'],
            peak_node_round_bytes=run['peak_node_round_bytes'],
            public_co_top_prec=last['public_co_top_prec'],
            consensus_pub_ari=last['consensus_pub_ari'],
            seconds=run['seconds'],
        ))

    for (seed, partition), group in sorted(by_context.items()):
        self_run = group.get(SELF_METHOD)
        ref_run = self_run or next(iter(group.values()))
        for method, run in sorted(group.items()):
            if run['provenance']['inputs_sha256'] != ref_run['provenance']['inputs_sha256']:
                raise ValueError('Paired inputs mismatch')
            if run['initial'] != ref_run['initial']:
                raise ValueError('Paired initial warm state mismatch across methods')
            if self_run is None or method == SELF_METHOD:
                continue
            s_last = self_run['evaluations'][-1]
            s_enc = [c['encoder'] for c in s_last['clients']]
            s_acc = 100.0 * float(np.mean([c['acc'] for c in s_enc]))
            s_worst = 100.0 * min(c['acc'] for c in s_enc)
            s_nmi = float(np.mean([c['nmi'] for c in s_enc]))
            s_ari = float(np.mean([c['ari'] for c in s_enc]))

            m_last = run['evaluations'][-1]
            m_enc = [c['encoder'] for c in m_last['clients']]
            m_acc = 100.0 * float(np.mean([c['acc'] for c in m_enc]))
            m_worst = 100.0 * min(c['acc'] for c in m_enc)
            m_nmi = float(np.mean([c['nmi'] for c in m_enc]))
            m_ari = float(np.mean([c['ari'] for c in m_enc]))
            paired.append(dict(
                seed=seed,
                partition=partition,
                method=method,
                round=m_last['round'],
                method_acc_pct=m_acc,
                self_acc_pct=s_acc,
                gain_over_self_pp=m_acc - s_acc,
                method_worst_pct=m_worst,
                self_worst_pct=s_worst,
                worst_gain_over_self_pp=m_worst - s_worst,
                nmi_gain_over_self=m_nmi - s_nmi,
                ari_gain_over_self=m_ari - s_ari,
                bytes=run['traffic']['total_bytes'],
            ))

    paired_by_pm = {}
    for row in paired:
        paired_by_pm.setdefault((row['partition'], row['method']), []).append(row)

    aggregate = []
    for partition, method in sorted({(r['partition'], r['method']) for r in summary}):
        same = [r for r in summary if r['partition'] == partition and r['method'] == method]
        p_rows = paired_by_pm.get((partition, method), [])
        co_precs = [r['public_co_top_prec'] for r in same if r['public_co_top_prec'] is not None]
        pub_aris = [r['consensus_pub_ari'] for r in same if r['consensus_pub_ari'] is not None]
        aggregate.append(dict(
            partition=partition,
            method=method,
            cases=len(same),
            mean_acc_pct=float(np.mean([r['acc_pct'] for r in same])),
            mean_worst_acc_pct=float(np.mean([r['worst_acc_pct'] for r in same])),
            mean_nmi=float(np.mean([r['nmi'] for r in same])),
            mean_ari=float(np.mean([r['ari'] for r in same])),
            mean_gain_over_self_pp=float(np.mean([r['gain_over_self_pp'] for r in p_rows])) if p_rows else 0.0,
            mean_worst_gain_over_self_pp=float(np.mean([r['worst_gain_over_self_pp'] for r in p_rows])) if p_rows else 0.0,
            mean_bytes=float(np.mean([r['bytes'] for r in same])),
            mean_co_top_prec=float(np.mean(co_precs)) if co_precs else None,
            mean_consensus_pub_ari=float(np.mean(pub_aris)) if pub_aris else None,
            mean_seconds=float(np.mean([r['seconds'] for r in same])),
        ))

    files = [
        ('curves.csv', curves),
        ('clients.csv', per_client),
        ('summary.csv', summary),
        ('aggregate_summary.csv', aggregate),
    ]
    if paired:
        files.append(('paired_vs_self.csv', paired))
    if diag_rows:
        files.append(('telemetry.csv', diag_rows))
    if choices:
        files.append(('center_choices.csv', choices))
    for name, rows in files:
        if rows:
            save_csv(out / name, rows, list(rows[0]))

    write(out / 'completed.json', dict(
        runs={
            str(Path('runs') / f"{r['seed']}_{r['partition']}_{r['method']}.json"):
            sha(out / 'runs' / f"{r['seed']}_{r['partition']}_{r['method']}.json")
            for r in runs
        },
        reports={name: sha(out / name) for name, rows in files if rows},
    ))
    print('Completed fair MLP comparison:', out, flush=True)
    for row in aggregate:
        print(
            f"  {row['partition']:13s} {row['method']:28s} "
            f"ACC={row['mean_acc_pct']:.2f}% (dSelf={row['mean_gain_over_self_pp']:+.2f}pp) "
            f"worst={row['mean_worst_acc_pct']:.2f}% bytes={row['mean_bytes']:.0f}",
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT / 'results_50')
    p.add_argument('--rounds', type=int, default=50)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--ae-epochs', type=int, default=5)
    p.add_argument('--w-pos', type=float, default=0.4)
    p.add_argument('--w-rep', type=float, default=0.1)
    p.add_argument('--mask-prob', type=float, default=0.2)
    p.add_argument('--ours-public-lr', type=float, default=3e-4)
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


if __name__ == '__main__':
    main()
