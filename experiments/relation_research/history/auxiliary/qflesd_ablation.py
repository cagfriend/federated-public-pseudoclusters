"""Strict controlled ablation for qflesd_local: peers vs pure-self vs shuffled vs local-only.

Key rigor upgrades over earlier screening:
1. scope='self' is PURE LOCAL (0 bytes): uses own 4-bit codes and own dense teacher,
   NOT the shared 4-bit aggregate.
2. scope='shuffled' uses the exact same peer wire packets and gradient magnitudes,
   but randomly permutes the candidate columns / edge targets so cross-client semantics
   are destroyed.
3. variant='local_only' performs zero public encoder updates (0 bytes), isolating whether
   switching SGD(0.1) -> Adam(lr) merely avoids hurting the private AE.
4. Wire packets for qflesd_local peers are byte-identical to mnist_dense_teacher (~94.4 MB / 300 rounds).
"""
import argparse
import copy
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import sha, write
from experiments.mnist_cold_start.run import config as cold_config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import ROOT, save_csv
from experiments.mnist_soft_teacher.run import configure_threads, soft_codes
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

TEMPERATURE = 0.1


def train_arm(arm, seed, partition, cfg, models, inputs, assessment, edges,
              *, dense_wire=None, candidate_width=112, extra_teacher=None,
              extra_is_self=False, extra_pairs=None, reverse_queries=0, reverse_is_self=False):
    """arm is one of:
       local_only
       baseline_peers
       qflesd_1e3_self, qflesd_1e3_peers, qflesd_1e3_shuffled
       qflesd_3e3_self, qflesd_3e3_peers
    """
    if dense_wire is None:
        dense_wire = dense.serialize_array
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))

    is_local_only = (arm == 'local_only')
    is_baseline = (arm == 'baseline_peers')
    is_self = arm.endswith('_self')
    is_shuffled = arm.endswith('_shuffled')
    communicates = (not is_local_only) and (not is_self)

    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4) if communicates else None
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

    pub_adam = None
    mom_enc = None
    if arm.startswith('qflesd_'):
        pub_lr = 0.003 if '3e3' in arm else 0.001
        pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=pub_lr) for c in clients]
        mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]

    def traffic():
        base = traffic_snapshot(protocol)
        return dict(up_bytes=base['up_bytes'] + up, down_bytes=base['down_bytes'] + down,
                    total_bytes=base['total_bytes'] + up + down, dense_up_bytes=up, dense_down_bytes=down)

    def evaluate(rnd):
        evaluations.append(dict(round=rnd,
                                clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
                                traffic=traffic()))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'],
                                        np.random.SeedSequence([seed, 1610, c.index, rnd])))

        orders = []
        if not is_local_only:
            codes = []
            for c, x in zip(clients, private, strict=True):
                fits[c.index], code = soft_codes(c, x, public, edges,
                                                 None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
                codes.append(code)
            if protocol is not None:
                protocol.exchange(codes)
                targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
            else:
                # Pure self control: own 4-bit soft co-clustering codes, 0 bytes
                targets = [x.astype(np.float64) / 15.0 for x in codes]

            queries, candidates = dense.graph(seed, rnd, len(public), candidate_width)
            base_rows = len(queries)
            if reverse_queries:
                rng = np.random.default_rng(np.random.SeedSequence([seed, 17235, rnd]))
                pool = np.setdiff1d(np.arange(len(public)), queries)
                reverse = rng.permutation(pool)[:reverse_queries]
                offsets = rng.permutation(base_rows)[:candidate_width]
                reverse_candidates = queries[(np.arange(len(reverse))[:, None] + offsets) % base_rows]
                queries = np.concatenate((queries, reverse))
                candidates = np.concatenate((candidates, reverse_candidates))
            wire_rows = base_rows if reverse_is_self else len(queries)
            teacher_scores = []
            extra_scores = []
            public_graphs = []
            for i, c in enumerate(clients):
                cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
                if i and communicates:
                    cosine[:wire_rows], n = dense_wire(cosine[:wire_rows], rnd, i, 1)
                    membership, m = dense_wire(membership, rnd, i, 2)
                    up += n + m
                if is_baseline:
                    teacher_scores.append(dense.teacher_from_wire(cosine, membership, queries, candidates))
                else:
                    cos_f = cosine.astype(np.float64) / 127.5 - 1.0
                    mem_f = membership.astype(np.float64)
                    tot = mem_f.sum(axis=1, keepdims=True)
                    mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
                    co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
                    teacher_scores.append((np.exp((cos_f - 1.0) / TEMPERATURE), np.exp((co_f - 1.0) / TEMPERATURE)))
                if extra_teacher is not None:
                    score, sent = extra_teacher(c, private[i], public, queries, candidates, rnd,
                                                transmit=bool(i and communicates and not extra_is_self))
                    extra_scores.append(score)
                    up += sent
                if extra_pairs is not None:
                    graph, sent = extra_pairs.observe(c, public, rnd, bool(i and communicates and not extra_is_self))
                    public_graphs.append(graph)
                    up += sent

            teachers = []
            pair_teachers = []
            for i in range(len(clients)):
                if is_baseline:
                    chosen = np.mean([v for j, v in enumerate(teacher_scores) if j != i], axis=0)
                else:
                    sel = [teacher_scores[i]] if is_self else [v for j, v in enumerate(teacher_scores) if j != i]
                    a = np.mean([v[0] for v in sel], axis=0)
                    b = np.mean([v[1] for v in sel], axis=0)
                    chosen = 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)
                    if reverse_is_self:
                        own_cos, own_co = (part[base_rows:] for part in teacher_scores[i])
                        chosen[base_rows:] = (0.5 * own_cos / own_cos.sum(axis=1, keepdims=True)
                                              + 0.5 * own_co / own_co.sum(axis=1, keepdims=True))
                    if extra_teacher is not None:
                        auxiliary = extra_scores[i] if is_self or extra_is_self else np.mean(
                            [v for j, v in enumerate(extra_scores) if j != i], axis=0)
                        chosen = (1 - extra_teacher.weight) * chosen + extra_teacher.weight * auxiliary
                if extra_pairs is not None:
                    graphs = [public_graphs[i]] if is_self or extra_is_self else [
                        value for j, value in enumerate(public_graphs) if j != i]
                    pairs, sent = extra_pairs.choose(
                        graphs, queries, candidates, rnd, i, bool(i and communicates and not extra_is_self),
                        own_graph=None if is_self or extra_is_self else public_graphs[i])
                    pair_teachers.append(pairs)
                    down += sent
                code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255).astype(np.uint8)
                if i and communicates:
                    code[:wire_rows], n = dense_wire(code[:wire_rows], rnd, i, 3)
                    down += n
                decoded = code.astype(np.float64)
                dist = decoded / decoded.sum(axis=1, keepdims=True)
                if is_shuffled:
                    rng_s = np.random.default_rng(np.random.SeedSequence([seed, 8801, rnd, i]))
                    # Permute query-to-teacher correspondence AND 4-bit edge targets
                    dist = dist[rng_s.permutation(len(dist))]
                    targets[i] = targets[i][rng_s.permutation(len(targets[i]))]
                teachers.append(torch.tensor(dist, dtype=torch.float32))

            for c, values, teacher in zip(clients, targets, teachers, strict=True):
                order = selected_edges(spec, seed, c.index, rnd)
                orders.append(order)
                if is_baseline:
                    for step, ids in enumerate(order.reshape(-1, cfg['relation_batch'])):
                        qrows = np.array_split(np.arange(len(queries)), cfg['public_steps'])[step]
                        vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                        left, right = inverse.reshape(-1, 2).T
                        c.public_optimizer.zero_grad(set_to_none=True)
                        features = c.model.encode(public[vertices])
                        similarity = (features[left] * features[right]).sum(dim=1)
                        target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                        loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                        all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                        z = c.model.encode(public[all_ids])
                        qindex = np.searchsorted(all_ids, queries[qrows])
                        cindex = np.searchsorted(all_ids, candidates[qrows])
                        logits = (z[qindex, None] * z[cindex]).sum(dim=2) / TEMPERATURE
                        loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                        loss.backward()
                        c.public_optimizer.step()
                else:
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
                        key_ids = [queries[qrows], candidates[qrows].ravel()]
                        if extra_pairs is not None:
                            pairs = pair_teachers[c.index][qrows]
                            key_ids.append(pairs.ravel())
                        all_ids = np.unique(np.concatenate(key_ids))
                        z = c.model.encode(public[all_ids])
                        qindex = np.searchsorted(all_ids, queries[qrows])
                        cindex = np.searchsorted(all_ids, candidates[qrows])
                        with torch.no_grad():
                            for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                                p_m.mul_(0.99).add_(p_s, alpha=0.01)
                            z_k = mom_enc[c.index](public[all_ids])
                        logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                        loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                        if extra_pairs is not None:
                            positive, negative = np.searchsorted(all_ids, pairs).T
                            gap = (z[qindex] * (z_k[negative] - z_k[positive])).sum(dim=1)
                            loss = loss + extra_pairs.weight * F.relu(extra_pairs.margin + gap).mean()
                        loss.backward()
                        opt.step()

        if traffic()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {traffic()['total_bytes']}")
        rows.append(dict(round=rnd, schedule=schedule_digest(orders) if orders else None, traffic=traffic()))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {partition} {arm} {rnd}/{cfg['rounds']}", flush=True)
    return dict(case=dict(seed=seed, partition=partition, arm=arm), initial=initial,
                rows=rows, evaluations=evaluations, traffic=traffic())


def run_case(args):
    seed, partition, data_dir, out, rounds, arms, manifest_hash = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, False)
        cfg = dict(cold_config(seed, False), public_encoder_lr=.1, rounds=rounds, max_bytes=120_000_000)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        rows, receipts = [], {}
        ref_init = None
        for arm in arms:
            run = train_arm(arm, seed, partition, cfg, models, inputs, assessment, edges)
            if ref_init is None:
                ref_init = run['initial']
            elif run['initial'] != ref_init:
                raise ValueError('Initial state mismatch across paired arms')
            run.update(provenance=provenance, manifest_sha256=manifest_hash)
            path = out / 'runs' / f'{seed}_{partition}_{arm}.json'
            write(path, run)
            receipts[path.name] = sha(path)
            for point in run['evaluations']:
                row = dict(seed=seed, partition=partition, arm=arm, round=point['round'],
                           bytes=point['traffic']['total_bytes'])
                for metric in ('encoder', 'native'):
                    for measure in ('acc', 'nmi', 'ari', 'largest'):
                        row[f'{metric}_{measure}'] = float(np.mean([c[metric][measure] for c in point['clients']]))
                    row[f'{metric}_worst'] = min(c[metric]['acc'] for c in point['clients'])
                rows.append(row)
        return rows, receipts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='iid,dirichlet_0.1')
    parser.add_argument('--arms', default='local_only,baseline_peers,qflesd_1e3_self,qflesd_1e3_peers,qflesd_1e3_shuffled,qflesd_3e3_self,qflesd_3e3_peers')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.jobs < 1:
        parser.error('Short ablation requires 1..100 rounds')
    arms = args.arms.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]
    parts = args.partitions.split(',')
    out, data_dir = args.output.resolve(), args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out) or (out.exists() and any(out.iterdir())):
        parser.error('Use a new empty output separate from data')
    manifest = dict(options=vars(args) | dict(output=str(out), data_dir=str(data_dir)),
                    source_sha256=sha(Path(__file__)))
    write(out / 'manifest.json', manifest)
    cases = [(s, p, data_dir, out, args.rounds, arms, sha(out / 'manifest.json'))
             for s, p in itertools.product(seeds, parts)]
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)), initializer=configure_threads) as pool:
        results = list(pool.map(run_case, cases))
    rows, receipts = [], {}
    for rr, hh in results:
        rows.extend(rr); receipts.update(hh)
    save_csv(out / 'curves.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=sha(out / 'manifest.json'), runs=receipts,
                                       report_sha256=sha(out / 'curves.csv')))
    print('Completed qflesd ablation:', out, flush=True)


if __name__ == '__main__':
    main()

