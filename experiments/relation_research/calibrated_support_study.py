"""Calibrated private-support-aware distillation study (short-only, <=100 rounds).

Previous methods and files remain untouched.
Key recalibration from offline support diagnostic (seeds 1501/1502):
- Old radius95 center-distance gave ~0.90-0.99 support even on unseen classes (AUC ~0.68-0.77).
- Private 5-NN feature distance survival rank (AUC 0.76-0.91) and AE reconstruction-error
  survival rank (AUC 0.73-0.82) cleanly separate covered vs uncovered public samples.
- Pair-gating distorts IID candidate distributions; query-level support gating + adaptive
  co-clustering channel gating avoids IID distortion while suppressing noisy non-IID co-clustering.
"""
import argparse
import copy
import itertools
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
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
from experiments.mnist_soft_teacher.run import configure_threads, soft_codes
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

from experiments.relation_research.validated_distill import wire_upper_bound
from experiments.relation_research.poe_distill import aggregate_teacher as raw_aggregate

TEMPERATURE = 0.1

# Each arm defines (signal_type, agg_mode, scope)
# signal_type: 'off' | 'knn5' | 'rec'
# agg_mode: 'off' | 'adapt_ch' | 'adapt_anchor' | 'cos_only' | 'q_co'
ARM_SPECS = {
    'esd_self':             ('off',  'off',          'self'),
    'esd_peers':            ('off',  'off',          'peers'),
    'cos_only_self':        ('off',  'cos_only',     'self'),
    'cos_only_peers':       ('off',  'cos_only',     'peers'),
    'knn_adapt_self':       ('knn5', 'adapt_ch',     'self'),
    'knn_adapt_peers':      ('knn5', 'adapt_ch',     'peers'),
    'knn_adapt_shuffled':   ('knn5', 'adapt_ch',     'shuffled'),
    'rec_adapt_self':       ('rec',  'adapt_ch',     'self'),
    'rec_adapt_peers':      ('rec',  'adapt_ch',     'peers'),
    'rec_adapt_shuffled':   ('rec',  'adapt_ch',     'shuffled'),
    'knn_anchor_self':      ('knn5', 'adapt_anchor', 'self'),
    'knn_anchor_peers':     ('knn5', 'adapt_anchor', 'peers'),
    'knn_anchor_shuffled':  ('knn5', 'adapt_anchor', 'shuffled'),
    'rec_anchor_self':      ('rec',  'adapt_anchor', 'self'),
    'rec_anchor_peers':     ('rec',  'adapt_anchor', 'peers'),
    'rec_anchor_shuffled':  ('rec',  'adapt_anchor', 'shuffled'),
}
ARMS = tuple(ARM_SPECS.keys())


def calibrated_wire_bound(cfg, signal_type):
    base = wire_upper_bound(cfg)
    if signal_type == 'off':
        return base
    return base + cfg['rounds'] * 5 * (16 + 512)


@torch.no_grad()
def encode_calibrated_support(client, private, public, signal_type):
    if signal_type == 'off':
        codes = np.full(len(public), 255, dtype=np.uint8)
        return codes, dict(mean_support=1.0, frac_low=0.0, frac_high=1.0)
    if signal_type == 'knn5':
        z_priv = client.model.encode(private).double().numpy()
        z_pub = client.model.encode(public).double().numpy()
        d_pp = np.maximum(0.0, 2.0 - 2.0 * (z_priv @ z_priv.T))
        np.fill_diagonal(d_pp, np.inf)
        k = min(5, len(z_priv) - 1)
        priv_vals = np.partition(d_pp, k, axis=1)[:, :k].mean(axis=1)
        d_pub = np.maximum(0.0, 2.0 - 2.0 * (z_pub @ z_priv.T))
        pub_vals = np.partition(d_pub, k, axis=1)[:, :k].mean(axis=1)
    elif signal_type == 'rec':
        def _mse(x):
            h = F.relu(client.model.encoder.linear(x))
            rec = torch.sigmoid(client.decoder(h))
            return ((rec - x) ** 2).mean(dim=1).double().numpy()
        priv_vals = _mse(private)
        pub_vals = _mse(public)
    else:
        raise ValueError(f'Unknown signal_type: {signal_type}')
    # Empirical survival rank in [0, 1]: fraction of private samples with distance/error >= public sample
    surv = (priv_vals[None, :] >= pub_vals[:, None]).mean(axis=1)
    codes = np.rint(np.clip(surv, 0.0, 1.0) * 255.0).astype(np.uint8)
    return codes, dict(
        mean_support=float(codes.mean() / 255.0),
        frac_low=float(np.mean(codes < 51)),    # < 0.2
        frac_high=float(np.mean(codes >= 128)), # >= 0.5
    )


def aggregate_calibrated(agg_mode, index, cos_list, mem_list, support_list, queries, candidates, is_self=False):
    if agg_mode == 'off':
        return raw_aggregate('esd_self' if is_self else 'esd_peers', index, cos_list, mem_list, queries, candidates)

    contributors = [index] if is_self else [j for j in range(len(cos_list)) if j != index]
    needed = set(contributors) | {index}
    views = {}
    for j in needed:
        cosine = cos_list[j].astype(np.float64) / 127.5 - 1.0
        q = mem_list[j].astype(np.float64)
        total = q.sum(axis=1, keepdims=True)
        q = np.divide(q, total, out=np.full_like(q, 1.0 / q.shape[1]), where=total != 0)
        co = (q[queries, None] * q[candidates]).sum(axis=2)
        ecos = np.exp((cosine - 1.0) / TEMPERATURE)
        eco = np.exp((co - 1.0) / TEMPERATURE)
        pco = eco / np.maximum(eco.sum(axis=1, keepdims=True), 1e-12)
        sup = support_list[j].astype(np.float64) / 255.0
        views[j] = (ecos, pco, sup)

    def raw_cos_dist(ids):
        a = np.mean([views[j][0] for j in ids], axis=0)
        return a / np.maximum(a.sum(axis=1, keepdims=True), 1e-12)

    if agg_mode == 'cos_only':
        return raw_cos_dist(contributors)

    def adapt_for(ids):
        pcos = raw_cos_dist(ids)
        w = np.stack([views[j][2][queries] for j in ids], axis=0)  # (M, Q)
        ws = w.sum(axis=0, keepdims=True)
        wn = np.divide(w, ws, out=np.full_like(w, 1.0 / len(ids)), where=ws > 0)
        pco = sum(wn[k, :, None] * views[j][1] for k, j in enumerate(ids))
        # Gate co-clustering weight in [0, 0.5] by mean query support of contributing experts
        gate = 0.5 * np.clip(w.mean(axis=0), 0.0, 1.0)[:, None]
        return (1.0 - gate) * pcos + gate * pco

    if is_self:
        return adapt_for([index])

    peer_dist = adapt_for(contributors)
    if agg_mode == 'adapt_anchor':
        own_dist = adapt_for([index])
        own_s = views[index][2][queries]
        peer_mean_s = np.mean([views[j][2][queries] for j in contributors], axis=0)
        # Blend own distribution when own support exceeds peers' mean support
        denom = own_s + peer_mean_s
        alpha = np.divide(0.5 * own_s, denom, out=np.full_like(own_s, 0.25), where=denom > 0)
        peer_dist = alpha[:, None] * own_dist + (1.0 - alpha[:, None]) * peer_dist

    if not np.isfinite(peer_dist).all() or np.any(peer_dist < 0) or not np.allclose(peer_dist.sum(axis=1), 1.0, atol=1e-12, rtol=0):
        raise ValueError('Invalid calibrated teacher distribution')
    return peer_dist


def train_arm(arm, seed, partition, cfg, models, inputs, assessment, edges):
    signal_type, agg_mode, scope = ARM_SPECS[arm]
    is_self = (scope == 'self')
    is_shuffled = (scope == 'shuffled')
    communicates = not is_self

    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))

    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4) if communicates else None
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations, support_records = [], [], []

    pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=0.001) for c in clients]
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

        codes = []
        for c, x in zip(clients, private, strict=True):
            fits[c.index], code = soft_codes(c, x, public, edges,
                                             None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
            codes.append(code)

        support_arrays = []
        for i, (c, x) in enumerate(zip(clients, private, strict=True)):
            sup, detail = encode_calibrated_support(c, x, public, signal_type)
            if signal_type != 'off' and i and communicates:
                sup, extra = dense.serialize_array(sup, rnd, i, 4)
                up += extra
            support_arrays.append(sup)
            if rnd in (1, 10, 25, 50, cfg['rounds']):
                support_records.append(dict(round=rnd, client=i, **detail))

        if protocol is not None:
            protocol.exchange(codes)
            targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
        else:
            targets = [x.astype(np.float64) / 15.0 for x in codes]

        queries, candidates = dense.graph(seed, rnd, len(public))
        cosine_arrays, membership_arrays = [], []
        for i, c in enumerate(clients):
            cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
            if i and communicates:
                cosine, n = dense.serialize_array(cosine, rnd, i, 1)
                membership, m = dense.serialize_array(membership, rnd, i, 2)
                up += n + m
            cosine_arrays.append(cosine)
            membership_arrays.append(membership)

        teachers = []
        for i in range(len(clients)):
            chosen = aggregate_calibrated(agg_mode, i, cosine_arrays, membership_arrays, support_arrays, queries, candidates, is_self)
            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255).astype(np.uint8)
            if i and communicates:
                code, n = dense.serialize_array(code, rnd, i, 3)
                down += n
            decoded = code.astype(np.float64)
            dist = decoded / decoded.sum(axis=1, keepdims=True)
            if is_shuffled:
                rng_s = np.random.default_rng(np.random.SeedSequence([seed, 8801, rnd, i]))
                dist = dist[rng_s.permutation(len(dist))]
                targets[i] = targets[i][rng_s.permutation(len(targets[i]))]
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
                all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                z = c.model.encode(public[all_ids])
                qindex = np.searchsorted(all_ids, queries[qrows])
                cindex = np.searchsorted(all_ids, candidates[qrows])
                with torch.no_grad():
                    for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                        p_m.mul_(0.99).add_(p_s, alpha=0.01)
                    z_k = mom_enc[c.index](public[all_ids])
                logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                loss.backward()
                opt.step()

        if traffic()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {traffic()['total_bytes']}")
        rows.append(dict(round=rnd, schedule=schedule_digest(orders), traffic=traffic()))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {partition} {arm} {rnd}/{cfg['rounds']}", flush=True)

    return dict(case=dict(seed=seed, partition=partition, arm=arm), initial=initial,
                rows=rows, evaluations=evaluations, traffic=traffic(),
                support_records=support_records, signal_type=signal_type, agg_mode=agg_mode)


def run_case(args):
    seed, part, data, out, rounds, arms, manifest_hash, resume = args
    with threadpool_limits(1):
        dataset = load_images(data, False, False)
        cfg = dict(cold_config(seed, False), public_encoder_lr=0.1, rounds=rounds, max_bytes=120000000)
        models, inputs, assessment, provenance = prepare(cfg, part, dataset)
        edges = make_matching(512, seed)
        rows = []
        receipts = {}
        signature = None
        for arm in arms:
            signal_type = ARM_SPECS[arm][0]
            path = out / 'runs' / f'{seed}_{part}_{arm}.json'
            receipt_path = path.with_suffix('.sha256.json')
            if resume and path.exists() and receipt_path.exists():
                receipt = read(receipt_path)
                if receipt['sha256'] != sha(path):
                    raise ValueError('Checksum mismatch')
                run = read(path)
                if run['manifest_sha256'] != manifest_hash or run['provenance'] != provenance:
                    raise ValueError('Provenance mismatch')
            else:
                start = time.perf_counter()
                run = train_arm(arm, seed, part, cfg, models, inputs, assessment, edges)
                run.update(provenance=provenance, manifest_sha256=manifest_hash,
                           elapsed_seconds=time.perf_counter() - start)
                write(path, run)
                write(receipt_path, dict(sha256=sha(path)))
            sig = (run['initial'], [r['schedule'] for r in run['rows']])
            if signature is None:
                signature = sig
            elif sig != signature:
                raise ValueError('Initial/sampling mismatch')
            actual = run['traffic']['total_bytes']
            if arm.endswith('_self'):
                if actual != 0:
                    raise ValueError('Self communicated')
            elif actual >= 120000000 or actual > calibrated_wire_bound(cfg, signal_type):
                raise ValueError(f'Budget violated: {actual}')
            receipts[path.name] = sha(path)
            for point in run['evaluations']:
                row = dict(seed=seed, partition=part, arm=arm, round=point['round'],
                           bytes=point['traffic']['total_bytes'])
                for metric in ('encoder', 'native'):
                    for field in ('acc', 'nmi', 'ari', 'largest'):
                        row[f'{metric}_{field}'] = float(np.mean([c[metric][field] for c in point['clients']]))
                    row[f'{metric}_worst'] = min(c[metric]['acc'] for c in point['clients'])
                    row[f'{metric}_max_largest'] = max(c[metric]['largest'] for c in point['clients'])
                rows.append(row)
        return rows, receipts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=50)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--seeds', default='1501,1502')
    p.add_argument('--partitions', default='iid,dirichlet_0.1')
    p.add_argument('--arms', default='esd_self,esd_peers,cos_only_self,cos_only_peers,knn_adapt_self,knn_adapt_peers,rec_adapt_self,rec_adapt_peers,knn_anchor_self,knn_anchor_peers')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if not 1 <= a.rounds <= 100 or a.jobs < 1:
        p.error('Short only: 1..100 rounds')
    arms = a.arms.split(',')
    seeds = [int(s) for s in a.seeds.split(',')]
    parts = a.partitions.split(',')
    if len(set(arms)) != len(arms) or any(x not in ARM_SPECS for x in arms):
        p.error('Unknown/duplicate arm')
    if len(set(seeds)) != len(seeds) or len(set(parts)) != len(parts) or any(x not in ('iid', 'dirichlet_0.1') for x in parts):
        p.error('Invalid contexts')
    out, data = a.output.resolve(), a.data_dir.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out):
        p.error('Paths overlap')
    options = {k: v for k, v in vars(a).items() if k != 'resume'}
    options.update(output=str(out), data_dir=str(data))
    manifest = dict(
        options=options,
        source_sha256=sha(Path(__file__)),
        configs={str(s): dict(cold_config(s, False), public_encoder_lr=0.1, rounds=a.rounds, max_bytes=120000000) for s in seeds},
        full_300_wire_upper_bound_support=95627510,
        full_300_wire_upper_bound_nosupport=94835510,
        dependencies={name: sha(ROOT / name) for name in (
            'experiments/mnist_trainable_relations/engine.py',
            'experiments/mnist_dense_teacher/run.py',
            'experiments/mnist_soft_teacher/run.py',
            'experiments/mnist_soft_teacher/wire.py',
            'experiments/public_scaling/codec.py',
            'experiments/public_scaling/protocol.py',
            'experiments/mnist_external_comparison/data.py',
            'experiments/mnist_cold_start/run.py',
        )},
        versions=dict(torch=str(torch.__version__), numpy=np.__version__),
        note='Short-only calibrated support study. Survival-rank support (5-NN feature distance or AE reconstruction MSE) uploaded as 512 uint8 scores/client/round (+792000B over 300 rounds). Query-level adaptive co-clustering gating preserves geometry channel exp-before-norm. Fixed 4-bit channel unchanged. Assessment remains private-fit KMeans.',
    )
    marker = out / 'manifest.json'
    if marker.exists():
        if not a.resume or read(marker) != manifest:
            p.error('Resume needs matching config/code/data')
    else:
        if out.exists() and any(out.iterdir()):
            p.error('Fresh empty output required')
        write(marker, manifest)
    cases = [(s, part, data, out, a.rounds, arms, sha(marker), a.resume)
             for s, part in itertools.product(seeds, parts)]
    with ProcessPoolExecutor(max_workers=min(a.jobs, len(cases)), initializer=configure_threads) as pool:
        results = list(pool.map(run_case, cases))
    rows, receipts = [], {}
    for rr, hh in results:
        rows += rr
        receipts.update(hh)
    save_csv(out / 'curves.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=sha(marker), runs=receipts, report_sha256=sha(out / 'curves.csv')))
    print('Completed calibrated support short study', out, flush=True)


if __name__ == '__main__':
    main()
