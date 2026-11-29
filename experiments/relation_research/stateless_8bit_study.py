"""Stateless single-8-bit-membership rotating-coordinator distillation study.

Removes the redundant 4-bit fixed-edge ScoreProtocol upload and handover re-registration.
Clients upload their 8-bit 512x10 soft membership matrix ONCE per round; the active
coordinator derives BOTH:
  1. the 256x112 dual-channel dense ESD teacher (excluding student), and
  2. the 256-edge linear-average soft co-clustering target (including all 6 clients),
     quantized to uint8 and sent back via lossless DEFLATE/RAW (kind=10, <=272 B/client).

Existing frozen implementations and archived results remain untouched.
"""
import argparse
import copy
import itertools
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import config as cold_config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import ROOT, save_csv
from experiments.mnist_soft_teacher.run import configure_threads, distances
from experiments.mnist_trainable_relations.engine import Client, fit_clusters
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.dense_wire import decode_packet, encode_packet
from experiments.relation_research.pair_graph_teacher import PairGraphTeacher
from experiments.relation_research.rotating_transport import Ledger, RoutedPairs

TEMPERATURE = 0.1
METHODS = ('anchored_stateless', 'pairgraph_local_stateless')


@torch.no_grad()
def fit_private_clusters(client, private, previous_fit):
    if previous_fit is not None:
        return previous_fit
    features = client.model.encode(private).double().numpy()
    centers = fit_clusters(features, client.cfg, client.index).cluster_centers_
    nearest = np.partition(distances(features, centers), 1, axis=1)[:, :2]
    temperature = max(float(np.median(nearest[:, 1] - nearest[:, 0])) / np.log(4.0), 1e-8)
    return centers, temperature


class StatelessRoutedWire:
    """Lossless uint8 packet transport routed to/from the active coordinator."""

    def __init__(self, ledger):
        self.ledger = ledger

    def __call__(self, array, rnd, client, kind):
        packet = encode_packet(array, rnd, client, kind)
        decoded = decode_packet(packet, array.shape, rnd, client, kind)
        if kind in (1, 2):
            src, dst, tag = client, self.ledger.leader, 'dense_up'
        elif kind == 3:
            src, dst, tag = self.ledger.leader, client, 'dense_down'
        elif kind == 10:
            src, dst, tag = self.ledger.leader, client, 'edge_down'
        else:
            raise ValueError(f'Unexpected packet kind: {kind}')
        self.ledger.add(len(packet), src, dst, tag)
        return decoded, len(packet)


def derive_fixed_edge_target_uint8(membership_arrays, edges):
    """Derive 256-edge mean soft co-clustering target from decoded 8-bit memberships."""
    left, right = edges.T
    per_client = []
    for mem in membership_arrays:
        q = mem.astype(np.float64)
        tot = q.sum(axis=1, keepdims=True)
        q = np.divide(q, tot, out=np.full_like(q, 1.0 / q.shape[1]), where=tot != 0)
        per_client.append((q[left] * q[right]).sum(axis=1))
    mean_co = np.mean(per_client, axis=0).clip(0.0, 1.0)
    return np.rint(mean_co * 255.0).astype(np.uint8).reshape(1, -1)


def stateless_upper_bound(rounds, period, with_pairs, rotating=True):
    """Strict 300-round upper bound for stateless single-8-bit protocol."""
    switches = sum(1 for r in range(2, rounds + 1) if ((r - 1) // period) % 6 != ((r - 2) // period) % 6) if rotating else 0
    # 5 non-aggregator clients per round:
    # dense cosine up (16+28672) + membership up (16+5120) + dense teacher down (16+28672) = 62512
    # edge target down (16+256) = 272
    per_client = 62512 + 272 + ((16 + 512 * 8 * 2) + (16 + 256 * 2) if with_pairs else 0)
    return rounds * 5 * per_client + switches * 1024


def train_stateless(method, seed, partition, cfg, models, inputs, assessment, edges, ledger):
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    extra_is_self = (method == 'pairgraph_local_stateless')
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(
        encoder=model_digest([c.model.encoder for c in clients]),
        head=model_digest([c.head for c in clients]),
        decoder=model_digest([c.decoder for c in clients]),
        pseudo=schedule_digest([c.pseudo.numpy() for c in clients]),
    )

    spec = SimpleNamespace(
        config=SimpleNamespace(samples=len(public), degree=1, public_edge_batch=cfg['relation_batch']),
        policy='fixed',
        steps=cfg['public_steps'],
    )
    fits = [None] * len(clients)
    wire = StatelessRoutedWire(ledger)
    extra_pairs = RoutedPairs(ledger)
    pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=0.001) for c in clients]
    mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]
    rows, evaluations = [], []

    def evaluate(rnd):
        evaluations.append(dict(
            round=rnd,
            clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
            traffic=ledger.snapshot(),
        ))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        ledger.begin(rnd)
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'],
                                        np.random.SeedSequence([seed, 1610, c.index, rnd])))

        for c, x in zip(clients, private, strict=True):
            fits[c.index] = fit_private_clusters(c, x, None if (rnd - 1) % 5 == 0 else fits[c.index])

        queries, candidates = dense.graph(seed, rnd, len(public), 112)
        teacher_scores = []
        membership_arrays = []
        public_graphs = []
        for i, c in enumerate(clients):
            cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
            if i != ledger.leader:
                cosine, _ = wire(cosine, rnd, i, 1)
                membership, _ = wire(membership, rnd, i, 2)
            membership_arrays.append(membership)
            cos_f = cosine.astype(np.float64) / 127.5 - 1.0
            mem_f = membership.astype(np.float64)
            tot = mem_f.sum(axis=1, keepdims=True)
            mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
            co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
            teacher_scores.append((np.exp((cos_f - 1.0) / TEMPERATURE), np.exp((co_f - 1.0) / TEMPERATURE)))
            graph, _ = extra_pairs.observe(c, public, rnd, bool(i != ledger.leader and not extra_is_self))
            public_graphs.append(graph)

        # Coordinator computes the fixed-edge target once from the already-received 8-bit memberships.
        edge_target_u8 = derive_fixed_edge_target_uint8(membership_arrays, edges)
        targets = []
        teachers = []
        pair_teachers = []
        for i in range(len(clients)):
            if i != ledger.leader:
                edge_recv, _ = wire(edge_target_u8, rnd, i, 10)
            else:
                edge_recv = edge_target_u8.copy()
            targets.append(edge_recv.ravel().astype(np.float64) / 255.0)

            sel = [v for j, v in enumerate(teacher_scores) if j != i]
            a = np.mean([v[0] for v in sel], axis=0)
            b = np.mean([v[1] for v in sel], axis=0)
            chosen = 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)

            graphs = [public_graphs[i]] if extra_is_self else [v for j, v in enumerate(public_graphs) if j != i]
            pairs, _ = extra_pairs.choose(
                graphs, queries, candidates, rnd, i, bool(i != ledger.leader and not extra_is_self),
                own_graph=None if extra_is_self else public_graphs[i],
            )
            pair_teachers.append(pairs)

            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255.0).astype(np.uint8)
            if i != ledger.leader:
                code, _ = wire(code, rnd, i, 3)
            decoded = code.astype(np.float64)
            dist = decoded / decoded.sum(axis=1, keepdims=True)
            teachers.append(torch.tensor(dist, dtype=torch.float32))

        orders = []
        for c, values, teacher in zip(clients, targets, teachers, strict=True):
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
            opt = pub_adam[c.index]
            q_splits = np.array_split(np.arange(len(queries)), 4)
            for step in range(4):
                qrows = q_splits[step]
                ids = order.reshape(-1, cfg['relation_batch'])[step % cfg['public_steps']]
                vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                left, right = inverse.reshape(-1, 2).T
                opt.zero_grad(set_to_none=True)
                features = c.model.encode(public[vertices])
                similarity = (features[left] * features[right]).sum(dim=1)
                target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                pairs = pair_teachers[c.index][qrows]
                all_ids = np.unique(np.concatenate([queries[qrows], candidates[qrows].ravel(), pairs.ravel()]))
                z = c.model.encode(public[all_ids])
                qindex = np.searchsorted(all_ids, queries[qrows])
                cindex = np.searchsorted(all_ids, candidates[qrows])
                with torch.no_grad():
                    for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                        p_m.mul_(0.99).add_(p_s, alpha=0.01)
                    z_k = mom_enc[c.index](public[all_ids])
                logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                positive, negative = np.searchsorted(all_ids, pairs).T
                gap = (z[qindex] * (z_k[negative] - z_k[positive])).sum(dim=1)
                loss = loss + extra_pairs.weight * F.relu(extra_pairs.margin + gap).mean()
                loss.backward()
                opt.step()

        if ledger.snapshot()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {ledger.snapshot()['total_bytes']}")
        rows.append(dict(round=rnd, schedule=schedule_digest(orders), traffic=ledger.snapshot()))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 50 == 0 or rnd == cfg['rounds']:
            print(f'{seed} {partition} {method} {rnd}/{cfg["rounds"]}', flush=True)

    return dict(
        case=dict(seed=seed, partition=partition, method=method),
        initial=initial,
        final_encoder=model_digest([c.model.encoder for c in clients]),
        rows=rows,
        evaluations=evaluations,
        traffic=ledger.snapshot(),
    )


def worker(task):
    seed, partition, method, data, out, rounds, period, manifest_sha, resume = task
    with threadpool_limits(1):
        cfg = dict(cold_config(seed, False), public_encoder_lr=.1, rounds=rounds, max_bytes=120000000)
        dataset = load_images(data, False, False)
        models, inputs, assessment, provenance = prepare(cfg, partition, dataset)
        path = out / 'runs' / f'{seed}_{partition}_{method}.json'
        receipt = path.with_suffix('.sha256.json')
        if resume and path.exists() and receipt.exists():
            if read(receipt)['sha256'] != sha(path):
                raise ValueError('Run checksum mismatch')
            run = read(path)
            if run['manifest_sha256'] != manifest_sha or run['provenance'] != provenance:
                raise ValueError('Run provenance mismatch')
            return run
        edges = make_matching(cfg['public_size'], seed)
        ledger = Ledger(period, True)
        start = time.perf_counter()
        run = train_stateless(method, seed, partition, cfg, models, inputs, assessment, edges, ledger)
        bound = stateless_upper_bound(rounds, period, with_pairs=(method == 'anchored_stateless'), rotating=True)
        if ledger.snapshot()['total_bytes'] > bound or bound >= cfg['max_bytes']:
            raise ValueError(f'Budget bound violated: actual={ledger.snapshot()["total_bytes"]} bound={bound}')
        nodes = ledger.node_rows()
        final = [n for n in nodes if n['round'] == rounds]
        run.update(
            config=cfg,
            method=method,
            seed=seed,
            partition=partition,
            provenance=provenance,
            manifest_sha256=manifest_sha,
            node_traffic=nodes,
            network_events=ledger.events,
            switches=ledger.switches,
            seconds=time.perf_counter() - start,
            final_encoder_sha256=run.pop('final_encoder'),
            upper_bound_bytes=bound,
            peak_node_cumulative_bytes=max(n['cumulative_total_bytes'] for n in final),
            peak_node_round_bytes=max(n['peak_round_total_bytes'] for n in final),
            edge_down_bytes=sum(e['bytes'] for e in ledger.events if e['kind'] == 'edge_down'),
            control_bytes=sum(e['bytes'] for e in ledger.events if e['kind'].startswith('control')),
        )
        write(path, run)
        write(receipt, dict(sha256=sha(path)))
        return run


def load_reference_runs(ref_zip):
    refs = {}
    with zipfile.ZipFile(ref_zip) as z:
        completed = json.loads(z.read('completed.json'))
        for name in completed['runs']:
            run = json.loads(z.read(PureWindowsPath(name).as_posix()))
            refs[(run['seed'], run['partition'], run['method'])] = run
    return refs


def save_reports(out, runs, ref_zip):
    refs = load_reference_runs(ref_zip) if ref_zip is not None else {}
    curves, nodes, summary, paired = [], [], [], []
    for run in runs:
        ctx = dict(seed=run['seed'], partition=run['partition'], method=run['method'])
        nodes.extend(dict(**ctx, **row) for row in run['node_traffic'])
        for ev in run['evaluations']:
            enc = [c['encoder'] for c in ev['clients']]
            nt = [n for n in run['node_traffic'] if n['round'] == ev['round']]
            curves.append(dict(
                **ctx,
                round=ev['round'],
                bytes=ev['traffic']['total_bytes'],
                peak_node_cumulative_bytes=max(n['cumulative_total_bytes'] for n in nt),
                peak_node_round_bytes=max(n['peak_round_total_bytes'] for n in nt),
                encoder_acc_pct=100.0 * float(np.mean([c['acc'] for c in enc])),
                worst_acc_pct=100.0 * min(c['acc'] for c in enc),
                nmi=float(np.mean([c['nmi'] for c in enc])),
                ari=float(np.mean([c['ari'] for c in enc])),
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
            edge_down_bytes=run['edge_down_bytes'],
            control_bytes=run['control_bytes'],
            switches=len(run['switches']),
            seconds=run['seconds'],
        ))

        if refs:
            orig_name = 'anchored_rotating' if run['method'] == 'anchored_stateless' else 'pairgraph_local_rotating'
            for ref_name in (orig_name, 'Hetero-SSFL_rotating', 'Hetero-SSFL_fixed', 'FedMKD_fixed'):
                other = refs.get((run['seed'], run['partition'], ref_name))
                if other is None:
                    continue
                if other['provenance']['inputs_sha256'] != run['provenance']['inputs_sha256']:
                    raise ValueError('Reference inputs_sha256 mismatch')
                if other['initial']['encoder'] != run['initial']['encoder']:
                    raise ValueError('Reference initial encoder mismatch')
                if ref_name == orig_name:
                    if [r['schedule'] for r in other['rows']][:len(run['rows'])] != [r['schedule'] for r in run['rows']]:
                        raise ValueError('Reference edge schedule mismatch')
                oe = next(e for e in other['evaluations'] if e['round'] == last['round'])
                oenc = [c['encoder'] for c in oe['clients']]
                o_acc = 100.0 * float(np.mean([c['acc'] for c in oenc]))
                o_worst = 100.0 * min(c['acc'] for c in oenc)
                o_bytes = oe['traffic']['total_bytes']
                ont = [n for n in other['node_traffic'] if n['round'] == last['round']]
                o_peak = max(n['cumulative_total_bytes'] for n in ont)
                o_rpeak = max(n['peak_round_total_bytes'] for n in ont)
                paired.append(dict(
                    seed=run['seed'],
                    partition=run['partition'],
                    method=run['method'],
                    reference=ref_name,
                    round=last['round'],
                    method_acc_pct=last['encoder_acc_pct'],
                    ref_acc_pct=o_acc,
                    acc_delta_pp=last['encoder_acc_pct'] - o_acc,
                    method_worst_pct=last['worst_acc_pct'],
                    ref_worst_pct=o_worst,
                    worst_delta_pp=last['worst_acc_pct'] - o_worst,
                    method_bytes=last['bytes'],
                    ref_bytes=o_bytes,
                    bytes_saved=o_bytes - last['bytes'],
                    bytes_saved_pct=100.0 * (1.0 - last['bytes'] / o_bytes),
                    method_peak_cum_bytes=run['peak_node_cumulative_bytes'],
                    ref_peak_cum_bytes=o_peak,
                    peak_cum_saved_pct=100.0 * (1.0 - run['peak_node_cumulative_bytes'] / o_peak),
                    method_peak_round_bytes=run['peak_node_round_bytes'],
                    ref_peak_round_bytes=o_rpeak,
                ))

    aggregate = []
    for partition, method in sorted({(r['partition'], r['method']) for r in summary}):
        same = [r for r in summary if r['partition'] == partition and r['method'] == method]
        aggregate.append(dict(
            partition=partition,
            method=method,
            cases=len(same),
            mean_acc_pct=float(np.mean([r['acc_pct'] for r in same])),
            mean_worst_acc_pct=float(np.mean([r['worst_acc_pct'] for r in same])),
            mean_nmi=float(np.mean([r['nmi'] for r in same])),
            mean_ari=float(np.mean([r['ari'] for r in same])),
            mean_bytes=float(np.mean([r['bytes'] for r in same])),
            mean_peak_node_cumulative_bytes=float(np.mean([r['peak_node_cumulative_bytes'] for r in same])),
            max_peak_node_round_bytes=max(r['peak_node_round_bytes'] for r in same),
        ))

    report_files = [('curves.csv', curves), ('node_traffic.csv', nodes), ('summary.csv', summary), ('aggregate_summary.csv', aggregate)]
    if paired:
        report_files.append(('paired_vs_original.csv', paired))
    for name, rows in report_files:
        save_csv(out / name, rows, list(rows[0]))
    write(out / 'completed.json', dict(
        runs={str(Path('runs') / f"{r['seed']}_{r['partition']}_{r['method']}.json"): sha(out / 'runs' / f"{r['seed']}_{r['partition']}_{r['method']}.json") for r in runs},
        reports={name: sha(out / name) for name, _ in report_files},
    ))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference-zip', type=Path, default=ROOT / 'outputs/mnist_rotating_comparison/results_full/complete_run.zip')
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--allow-full', action='store_true')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--rotation-period', type=int, default=10)
    p.add_argument('--seeds', default='1501,1502')
    p.add_argument('--partitions', default='iid,dirichlet_0.1')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if not 1 <= a.rounds <= (300 if a.allow_full else 100) or a.rotation_period < 1 or a.jobs < 1:
        p.error('Invalid rounds/jobs/rotation-period')
    seeds = [int(s) for s in a.seeds.split(',')]
    parts = a.partitions.split(',')
    if any(x not in ('iid', 'dirichlet_0.1') for x in parts) or len(set(seeds)) != len(seeds) or len(set(parts)) != len(parts):
        p.error('Invalid contexts')
    out, data = a.output.resolve(), a.data_dir.resolve()
    ref_zip = a.reference_zip.resolve() if a.reference_zip and a.reference_zip.exists() else None
    if out.is_relative_to(data) or data.is_relative_to(out):
        p.error('Data/output overlap')
    manifest = dict(
        rounds=a.rounds,
        seeds=seeds,
        partitions=parts,
        rotation_period=a.rotation_period,
        methods=METHODS,
        reference_zip_sha256=sha(ref_zip) if ref_zip else None,
        sources={f: sha(Path(__file__).parent / f) for f in ('stateless_8bit_study.py', 'rotating_transport.py', 'pair_graph_teacher.py', 'dense_wire.py')},
        dependencies={f: sha(ROOT / f) for f in (
            'experiments/mnist_dense_teacher/run.py',
            'experiments/mnist_soft_teacher/run.py',
            'experiments/mnist_external_comparison/data.py',
            'experiments/mnist_trainable_relations/engine.py',
            'experiments/mnist_cold_start/run.py',
        )},
        versions=dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__),
        note='Stateless single-8-bit-membership protocol: no 4-bit fixed-edge upload, no ScoreProtocol setup/re-registration. Fixed-edge target derived at coordinator from received 8-bit memberships and sent down as uint8 (kind=10).',
    )
    marker = out / 'manifest.json'
    if marker.exists():
        if not a.resume or read(marker) != json.loads(json.dumps(manifest)):
            p.error('Resume requires exact code/config')
    else:
        if out.exists() and any(out.iterdir()):
            p.error('Fresh empty output required')
        write(marker, manifest)
    tasks = [(s, part, m, data, out, a.rounds, a.rotation_period, sha(marker), a.resume)
             for s, part, m in itertools.product(seeds, parts, METHODS)]
    with ProcessPoolExecutor(max_workers=min(a.jobs, len(tasks)), initializer=configure_threads) as pool:
        runs = list(pool.map(worker, tasks))
    save_reports(out, runs, ref_zip)
    print('Completed stateless 8-bit study:', out, flush=True)


if __name__ == '__main__':
    main()
