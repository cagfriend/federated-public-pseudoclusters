"""Compare per-round teacher fitting with periodic centers and consensus."""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import SEEDS, PARTITIONS, config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_trainable_relations.engine import Client, fit_clusters, traffic_snapshot
from experiments.public_budget.student import selected_edges, schedule_digest
from experiments.public_scaling.certification import hard_relations, make_matching
from experiments.public_scaling.protocol import RelationProtocol

OUTPUT = ROOT / 'outputs/mnist_teacher_refresh'
REFERENCE = ROOT / 'outputs/mnist_kmeans_teacher/results_full'
METHODS = ('center5_aggregate', 'center5_self', 'consensus5_aggregate', 'consensus5_self')


def train(case, cfg, models, inputs, assessment, edges, truth):
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, inputs['private'], strict=True))]
    aggregate = case['method'].endswith('_aggregate')
    consensus = case['method'].startswith('consensus5')
    protocol = RelationProtocol(edges, len(inputs['public']), cfg['classes'], tuple(cfg['widths']), adaptive=True) if aggregate else None
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]), head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]), pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(inputs['public']), degree=1, public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    setup = traffic_snapshot(protocol)
    previous = setup
    centers = [None] * len(clients)
    bits = None
    rows, evaluations = [], []

    def evaluate(rnd):
        evaluations.append(dict(round=rnd, clients=[c.evaluate(x, assessment) for c, x in zip(clients, inputs['private'], strict=True)], traffic=traffic_snapshot(protocol)))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        start = time.perf_counter()
        for c, private in zip(clients, inputs['private'], strict=True):
            order = batches(len(private), cfg['ae_batch_size'], np.random.SeedSequence([cfg['seed'], 1610, c.index, rnd]))
            c.update_private(private, order)
        private_seconds = time.perf_counter() - start
        refresh = (rnd - 1) % 5 == 0
        start = time.perf_counter()
        if refresh or not consensus:
            bits = []
            for c in clients:
                with torch.no_grad():
                    if refresh:
                        features = c.model.encode(inputs['private'][c.index]).double().numpy()
                        centers[c.index] = fit_clusters(features, cfg, c.index)
                    public_features = c.model.encode(inputs['public']).double().numpy()
                labels = centers[c.index].predict(public_features)
                bits.append(hard_relations(labels, edges))
        teacher_seconds = time.perf_counter() - start
        start = time.perf_counter()
        if protocol and (refresh or not consensus):
            protocol.exchange(bits)
            if any(not np.array_equal(v, np.sum(bits, axis=0)) for v in protocol.client_counts):
                raise ValueError('Incorrect aggregate')
        wire_seconds = time.perf_counter() - start
        start = time.perf_counter()
        orders = []
        for c in clients:
            order = selected_edges(spec, cfg['seed'], c.index, rnd)
            orders.append(order)
            targets = protocol.client_counts[c.index].astype(np.float64) / len(clients) if aggregate else bits[c.index].astype(np.float64)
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
                    raise ValueError('Nonfinite loss')
                loss.backward()
                c.public_optimizer.step()
        public_seconds = time.perf_counter() - start
        current = traffic_snapshot(protocol)
        delta = {k: current[k]-previous[k] for k in current}
        previous = current
        rows.append(dict(round=rnd, refresh=refresh, teacher_bits=[np.packbits(x, bitorder='little').tobytes().hex() for x in bits],
                         aggregate_counts=np.sum(bits, axis=0).tolist() if aggregate else None,
                         public_schedule_sha256=schedule_digest(orders), traffic=delta, private_seconds=private_seconds,
                         teacher_seconds=teacher_seconds, wire_seconds=wire_seconds, public_seconds=public_seconds))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 50 == 0 or rnd == cfg['rounds']:
            print(f"{case['seed']} {case['partition']} {case['method']} {rnd}/{cfg['rounds']}", flush=True)
    final = traffic_snapshot(protocol)
    if any(setup[k] + sum(r['traffic'][k] for r in rows) != final[k] for k in final):
        raise ValueError('Traffic ledger mismatch')
    return dict(case=case, initial=initial, final_encoder=model_digest([c.model.encoder for c in clients]),
                setup=setup, traffic=final, rows=rows, evaluations=evaluations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=('full', 'smoke'), default='full')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    smoke = args.preset == 'smoke'
    out = (args.output or OUTPUT / f'results_{args.preset}').resolve()
    for protected in (args.data_dir.resolve(), REFERENCE.resolve()):
        if out.is_relative_to(protected) or protected.is_relative_to(out):
            parser.error('Output must be separate from data and historical results')
    cfgs = {str(s): dict(config(s, smoke), public_encoder_lr=.1) for s in SEEDS}
    sources = [Path(__file__), Path(__file__).parents[1] / 'mnist_trainable_relations/engine.py', Path(__file__).parents[1] / 'mnist_feature_votes/run.py', Path(__file__).parents[1] / 'public_scaling/protocol.py', Path(__file__).parents[1] / 'public_scaling/codec.py']
    manifest = dict(preset=args.preset, configs=cfgs, methods=list(METHODS), sources={str(p.resolve()): sha(p) for p in sources},
                    reference_sha256=None if smoke else sha(REFERENCE / 'completed.json'), torch=str(torch.__version__), numpy=np.__version__)
    marker = out / 'manifest.json'
    if marker.exists() and (not args.resume or read(marker) != manifest):
        parser.error('Use --resume with the same inputs and code, or choose another output')
    if not marker.exists() and out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = load_images(args.data_dir.resolve(), False, smoke)
    write(marker, manifest)
    mh = sha(marker)
    reference = None if smoke else read(REFERENCE / 'completed.json')
    if reference and sha(REFERENCE / 'manifest.json') != reference['manifest_sha256']:
        raise ValueError('Historical manifest mismatch')
    curves, rounds, receipts = [], [], {}
    with threadpool_limits(1):
        for seed in SEEDS:
            cfg = cfgs[str(seed)]
            edges = make_matching(cfg['public_size'], seed)
            for partition in PARTITIONS:
                models, inputs, assessment, provenance = prepare(cfg, partition, data)
                truth = hard_relations(data[1].numpy()[provenance['ids']['public']], edges)
                group = {}
                for method in METHODS:
                    case = dict(seed=seed, partition=partition, method=method)
                    path = out / 'runs' / f'{seed}_{partition}_{method}.json'
                    receipt = path.with_suffix('.sha256.json')
                    if args.resume and path.exists() and receipt.exists():
                        if read(receipt) != {'sha256': sha(path)}:
                            raise ValueError('Run checksum mismatch')
                        run = read(path)
                        if run['case'] != case or run['provenance'] != provenance or run['manifest_sha256'] != mh:
                            raise ValueError('Run provenance mismatch')
                    else:
                        start = time.perf_counter()
                        run = train(case, cfg, models, inputs, assessment, edges, truth)
                        run.update(provenance=provenance, manifest_sha256=mh, wall_seconds=time.perf_counter()-start)
                        write(path, run)
                        write(receipt, {'sha256': sha(path)})
                    receipts[path.name] = sha(path)
                    group[method] = run
                if not smoke:
                    for mode in ('aggregate', 'self'):
                        name = f'{seed}_{partition}_kmeans_{mode}.json'
                        path = REFERENCE / 'runs' / name
                        if sha(path) != reference['runs'][name]:
                            raise ValueError('Historical run checksum mismatch')
                        old = read(path)
                        if old['provenance'] != provenance:
                            raise ValueError('Historical data mismatch')
                        group[f'every1_{mode}'] = old
                anchor = group[METHODS[0]]
                for method, run in group.items():
                    if run['initial'] != anchor['initial'] or len(run['rows']) != cfg['rounds'] or any(a['public_schedule_sha256'] != b['public_schedule_sha256'] for a, b in zip(run['rows'], anchor['rows'], strict=True)):
                        raise ValueError('Different initialization or schedule')
                    if [x['round'] for x in run['evaluations']] != sorted(evaluation_rounds(cfg['rounds'])):
                        raise ValueError('Missing checkpoints')
                    for point in run['evaluations']:
                        entry = dict(seed=seed, partition=partition, method=method, round=point['round'], **point['traffic'])
                        for view in ('encoder', 'native'):
                            values = [c[view] for c in point['clients']]
                            for metric in ('acc', 'nmi', 'ari'):
                                entry[f'{view}_{metric}_pct'] = 100 * float(np.mean([v[metric] for v in values]))
                            entry[f'{view}_worst_acc_pct'] = 100 * min(v['acc'] for v in values)
                            entry[f'{view}_single_clients'] = sum(v['occupied'] == 1 for v in values)
                            entry[f'{view}_largest_pct'] = 100 * max(v['largest'] for v in values)
                        curves.append(entry)
                    for row in run['rows']:
                        votes = np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(v), dtype=np.uint8), bitorder='little', count=len(edges)) for v in row['teacher_bits']])
                        rounds.append(dict(seed=seed, partition=partition, method=method, round=row['round'],
                            refresh=(row['round']-1)%5 == 0 if not method.startswith('every1') else True,
                            predicted_same=int(votes.sum()), true_positive=int((votes*truth).sum()), actual_same=int(truth.sum())*len(votes),
                            teacher_seconds=row['teacher_seconds'], private_seconds=row['private_seconds'],
                            public_seconds=row['public_seconds'], wire_seconds=row['wire_seconds'], **row['traffic']))
    for name, rows in (('curves', curves), ('rounds', rounds)):
        save_csv(out / f'{name}.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=mh, runs=receipts, reports={name: sha(out / f'{name}.csv') for name in ('curves','rounds')}))
    print(f'Finished {len(receipts)} trajectories: {out}', flush=True)


if __name__ == '__main__':
    main()
