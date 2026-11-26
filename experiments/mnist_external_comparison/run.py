"""Run a paired 300-round MNIST comparison with three nested graph sizes."""

import argparse
import copy
import csv
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.early_cluster_guard import engine as guard_engine
from experiments.external_pilot import common, flesd
from experiments.external_pilot.prepare import read, sha, write
from experiments.private_corrected_guard.engine import CorrectedGuardOurs
from experiments.public_budget.student import Coverage, update
from experiments.public_scaling.certification import make_matching
from experiments.snapshot_external_comparison import run as reference, selection

from .data import GraySSLModel, augment_digits, load_images, prepare
from .wire import CompactWire


ROOT = reference.ROOT
DEFAULT_OUTPUT = ROOT / 'outputs' / 'mnist_external_comparison'
SEEDS = (1401, 1402)
PARTITIONS = ('iid', 'dirichlet_0.1')
DEGREES = (1, 4, 8)
EXTERNAL = reference.EXTERNAL
METHODS = ('D-256', 'D-1024', 'D-2048', *EXTERNAL)
DEGREE_BY_METHOD = dict(zip(METHODS[:3], DEGREES, strict=True))


def configuration(seed, smoke):
    cfg = reference.cfg_for('full', seed)
    cfg.update(dataset='MNIST', rounds=2 if smoke else 300, eval_every=1 if smoke else 10,
               capacities=[20, 40, 60] * 2 if smoke else [250, 500, 750] * 2,
               public_size=256 if smoke else 512, test_size=120 if smoke else 2000,
               widths=[32] * 3 + [64] * 3 if smoke else cfg['widths'],
               global_width=64 if smoke else cfg['global_width'])
    return cfg


def nested_graphs(samples, seed):
    base = make_matching(samples, seed).astype(np.int64)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 512]))
    pairs = base[rng.permutation(len(base))]
    swaps = rng.integers(0, 2, len(pairs), dtype=bool)
    left, right = pairs.copy().T
    left[swaps], right[swaps] = right[swaps], left[swaps]
    shifts = [0, 1, *rng.choice(np.arange(2, len(pairs)), 6, replace=False)]
    matchings = [np.sort(np.column_stack((left, np.roll(right, shift))), axis=1) for shift in shifts]
    graphs = {}
    for degree in DEGREES:
        edges = np.concatenate(matchings[:degree])
        edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))].astype(np.uint32)
        if (len(edges) != samples * degree // 2 or len(np.unique(edges, axis=0)) != len(edges)
                or np.any(edges[:, 0] >= edges[:, 1])
                or not np.all(np.bincount(edges.ravel(), minlength=samples) == degree)):
            raise ValueError('Invalid regular graph')
        graphs[degree] = edges
    if not np.array_equal(graphs[1], base):
        raise ValueError('Degree-one graph differs from the existing matching')
    return graphs


def reset_rng(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


def audit_external(cfg, models, train):
    """Verify that the external wire changes preserve two rounds of training."""
    records = []
    seed = cfg['seed']
    for method in EXTERNAL:
        traces = []
        for wire in (common.Wire(), CompactWire(cfg)):
            reset_rng(seed)
            algorithm = reference.make(method, copy.deepcopy(models), cfg, wire, train)
            trace = []
            for rnd in (1, 2):
                stats = algorithm.round(train['private'], train['public'], seed, rnd)
                trace.append((stats, common.model_digest(algorithm.models)))
            traces.append((trace, wire.snapshot()))
        if traces[0][0] != traces[1][0]:
            raise ValueError(f'{method} transport changed training')
        records.append(dict(method=method, rounds=2, original=traces[0][1],
                            compact=traces[1][1], layouts=wire.layouts))
    return records


def run_case(case, cfg, initial, train, evaluation, edges, snapshot):
    method = case['method']
    degree = DEGREE_BY_METHOD.get(method)
    ours = degree is not None
    seed = cfg['seed']
    models = copy.deepcopy(initial)
    result = dict(case=case, status='completed', initial_digest=common.model_digest(models))
    reset_rng(seed)
    wire = CompactWire(cfg)
    features = None
    if ours:
        selected, selection_records = snapshot
        result['selection'] = selection_records
        if any(record['selected'] is None for record in selection_records):
            return dict(result, status='initialization_blocked')
        models = copy.deepcopy(selected)
        selected_digest = common.model_digest(models)
        with patch('experiments.external_pilot.ours.make_matching', return_value=edges):
            algorithm = CorrectedGuardOurs(models, cfg, wire, train['private'], train['public'],
                                           initialization='centers', strength=.5,
                                           until=cfg['rounds'], all_clients=True)
        algorithm.config.degree = degree
        result['graph_sha256'] = hashlib.sha256(edges.astype('<u4').tobytes()).hexdigest()
        result['selected_model_digest'] = selected_digest
        result['initial_head_digest'] = algorithm.state_digest()
        with torch.no_grad():
            features = [model.encode(evaluation['test']).double().numpy() for model in models]
        for client, record in enumerate(selection_records):
            chosen = record['candidates'][record['selected']]
            if (reference.digest(algorithm.pseudo[client]) != chosen['pseudo_digest']
                    or reference.digest(algorithm.centers[client]) != chosen['centers_digest']):
                raise ValueError('Snapshot screening and head initialization disagree')
        traffic = algorithm.traffic
    else:
        algorithm = reference.make(method, models, cfg, wire, train)
        traffic = wire.snapshot

    rows, evaluations, orders = [], [], []
    coverage = Coverage(len(models), edges, cfg['public_size']) if ours else None
    audited = 0

    def checked_update(*args):
        loss, endpoints, chosen = update(*args)
        expected = cfg['public_steps'] * cfg['relation_batch']
        if len(chosen) != expected or len(np.unique(chosen)) != expected:
            raise ValueError('Graph variants used different public training budgets')
        orders.append(chosen)
        return loss, endpoints, chosen

    def assess(rnd):
        evaluations.append(dict(round=rnd, traffic=traffic(),
                                **reference.assessment(algorithm, train, evaluation, cfg, features)))

    assess(0)
    start_bytes = traffic().get('total_bytes', 0)
    previous = traffic()
    with patch.object(guard_engine, 'update', checked_update):
        for rnd in range(1, cfg['rounds'] + 1):
            orders.clear()
            algorithm.round(train['private'], train['public'], seed, rnd)
            total = traffic()
            delta = {key: total.get(key, 0) - previous.get(key, 0)
                     for key in ('up_bytes', 'down_bytes', 'total_bytes')}
            if delta['total_bytes'] != delta['up_bytes'] + delta['down_bytes']:
                raise ValueError('Invalid communication ledger')
            row = dict(round=rnd, traffic=delta)
            previous = total
            if ours:
                if len(orders) != len(models):
                    raise ValueError('Missing student edge selections')
                audited += algorithm.audit()
                row.update(mean_teacher_positive=float(algorithm.protocol.counts.mean() / len(models)),
                           teacher_positive_by_client=[float(r.mean()) for r in algorithm.last_relations],
                           public_edges_per_client=len(orders[0]))
                row.update(coverage.observe(orders))
                row['unique_edges_seen_by_client'] = coverage.seen.sum(axis=1).tolist()
            rows.append(row)
            if rnd % cfg['eval_every'] == 0:
                assess(rnd)
            if rnd % 50 == 0 or rnd == cfg['rounds']:
                print(f'{case["seed"]} {case["partition"]} {method}: {rnd}/{cfg["rounds"]}', flush=True)

    final_traffic = traffic()
    if sum(row['traffic']['total_bytes'] for row in rows) + start_bytes != final_traffic['total_bytes']:
        raise ValueError('Cumulative bytes do not match the round ledger')
    if ours and (common.model_digest(models) != selected_digest or audited != cfg['rounds'] * len(models) * len(edges)):
        raise ValueError('Frozen encoder or complete relation audit failed')
    return dict(result, edges=None if edges is None else len(edges), rows=rows, evaluations=evaluations,
                traffic=final_traffic, wire_layouts=wire.layouts, relation_audits=audited)


def save_csv(path, rows, fields):
    temporary = path.with_suffix('.csv.part')
    with temporary.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(out, entries, last_round):
    curves, pairs, statuses = [], [], []
    by_case = {}
    matched_heads = {}
    for entry in entries:
        case = entry['case']
        statuses.append(dict(**case, status=entry['status']))
        if entry['status'] != 'completed':
            continue
        key = (case['seed'], case['partition'])
        if case['method'] in DEGREE_BY_METHOD:
            head = (entry['selected_model_digest'], entry['initial_head_digest'])
            if matched_heads.setdefault(key, head) != head:
                raise ValueError('Graph variants had different initial heads')
        for point in entry['evaluations']:
            quality = reference.quality(point['clients'])
            native = [row['native_head'] for row in point['clients'] if 'native_head' in row]
            rnd = point['round']
            row = dict(**case, round=rnd, edges=entry['edges'], acc_pct=100 * quality['acc'],
                       worst_acc_pct=100 * quality['worst_acc'], worst_largest_pct=100 * quality['worst_largest'],
                       native_acc_pct=100 * reference.mean(c['acc'] for c in native) if native else None,
                       native_worst_largest_pct=100 * max(c['largest'] for c in native) if native else None,
                       up_bytes=point['traffic'].get('up_bytes', 0), down_bytes=point['traffic'].get('down_bytes', 0),
                       total_bytes=point['traffic'].get('total_bytes', 0),
                       teacher_positive=entry['rows'][rnd-1].get('mean_teacher_positive') if rnd else None)
            curves.append(row)
            by_case[(*key, case['method'], rnd)] = row

    checkpoints = {200, last_round}
    for seed in SEEDS:
        for partition in PARTITIONS:
            for rnd in sorted(checkpoints):
                for method in DEGREE_BY_METHOD:
                    ours = by_case.get((seed, partition, method, rnd))
                    if ours is None:
                        continue
                    earlier_graphs = tuple(other for other, degree in DEGREE_BY_METHOD.items()
                                           if degree < DEGREE_BY_METHOD[method])
                    baselines = EXTERNAL + earlier_graphs
                    for baseline in baselines:
                        other = by_case.get((seed, partition, baseline, rnd))
                        if other is None:
                            continue
                        pairs.append(dict(seed=seed, partition=partition, round=rnd, method=method, baseline=baseline,
                                          ours_acc_pct=ours['acc_pct'], baseline_acc_pct=other['acc_pct'],
                                          acc_delta_pp=ours['acc_pct'] - other['acc_pct'],
                                          ours_bytes=ours['total_bytes'], baseline_bytes=other['total_bytes'],
                                          bytes_saved=other['total_bytes'] - ours['total_bytes']))

    curve_fields = ('seed', 'partition', 'method', 'round', 'edges', 'acc_pct', 'worst_acc_pct', 'worst_largest_pct',
                    'native_acc_pct', 'native_worst_largest_pct', 'up_bytes', 'down_bytes', 'total_bytes', 'teacher_positive')
    pair_fields = ('seed', 'partition', 'round', 'method', 'baseline', 'ours_acc_pct', 'baseline_acc_pct',
                   'acc_delta_pp', 'ours_bytes', 'baseline_bytes', 'bytes_saved')
    save_csv(out / 'curves.csv', curves, curve_fields)
    save_csv(out / 'checkpoints.csv', [row for row in curves if row['round'] in checkpoints], curve_fields)
    save_csv(out / 'paired.csv', pairs, pair_fields)
    save_csv(out / 'statuses.csv', statuses, ('seed', 'partition', 'method', 'status'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=('full', 'smoke'), default='full')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    smoke = args.preset == 'smoke'
    out = (args.output or DEFAULT_OUTPUT / f'results_{args.preset}').resolve()
    dataset_path = args.data_dir.resolve()
    if out.is_relative_to(dataset_path) or dataset_path.is_relative_to(out):
        parser.error('Output and dataset paths must be separate')
    manifest_path = out / 'manifest.json'
    configs = {str(seed): configuration(seed, smoke) for seed in SEEDS}
    jobs = [dict(seed=seed, partition=p, method=m) for seed in SEEDS for p in PARTITIONS for m in METHODS]
    manifest = dict(preset=args.preset, dataset=None if smoke else str(dataset_path), configs=configs, jobs=jobs,
                    sources=reference.sources(), torch=str(torch.__version__), numpy=np.__version__)
    if manifest_path.exists() and (not args.resume or manifest != read(manifest_path)):
        parser.error('This directory requires --resume and the same configuration and source files')
    if not manifest_path.exists() and out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not smoke:
        print(f'Loading MNIST: {dataset_path}', flush=True)
    data = load_images(dataset_path, args.download, smoke)
    write(manifest_path, manifest)
    manifest_sha = sha(manifest_path)
    entries, run_hashes = [], {}

    with (threadpool_limits(1), patch.object(common, 'SSLModel', GraySSLModel),
          patch.object(selection, 'SSLModel', GraySSLModel), patch.object(common, 'augment', augment_digits),
          patch.object(flesd, 'augment', augment_digits)):
        for seed in SEEDS:
            cfg = configs[str(seed)]
            graphs = nested_graphs(cfg['public_size'], seed)
            for partition in PARTITIONS:
                models, train, evaluation, provenance = prepare(cfg, partition, data)
                initial_digest = common.model_digest(models)
                if not (out / 'codec_audit.json').exists():
                    write(out / 'codec_audit.json', audit_external(cfg, models, train))
                snapshot = selection.select_models(cfg, copy.deepcopy(models), train)
                for method in METHODS:
                    case = dict(seed=seed, partition=partition, method=method)
                    name = f'{seed}_{partition}_{method}.json'
                    path = out / 'runs' / name
                    if path.exists():
                        entry = read(path)
                        if (entry['manifest_sha256'] != manifest_sha or entry['case'] != case
                                or entry['initial_digest'] != initial_digest or entry['provenance'] != provenance):
                            raise ValueError(f'Resume mismatch: {path}')
                    else:
                        graph = graphs.get(DEGREE_BY_METHOD.get(method))
                        entry = run_case(case, cfg, models, train, evaluation, graph, snapshot)
                        entry.update(manifest_sha256=manifest_sha, provenance=provenance)
                        write(path, entry)
                    entries.append(entry)
                    run_hashes[name] = sha(path)
                    print(f'[{len(entries)}/{len(jobs)}] {name}: {entry["status"]}', flush=True)

    summarize(out, entries, cfg['rounds'])
    completed = sum(entry['status'] == 'completed' for entry in entries)
    write(out / 'completed.json', dict(completed=completed, planned=len(jobs), runs=run_hashes))
    print(f'Finished {completed}/{len(jobs)} trajectories: {out}', flush=True)


if __name__ == '__main__':
    main()
