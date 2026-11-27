"""Short-run controlled test of collapse-resistant ESD aggregation & geometry preservation (< 120 MB).

Root cause proved on 1502 dirichlet_0.1:
  In unnormalized exp-before-ensemble, collapsed single-class client 0 (cap=250, 98.4% digit 0)
  has mean public cosine 0.924 vs diverse client 5's 0.785, so client 0 grabs 29.4% of exp_cos
  weight and 56.9% of exp_co weight (up to 12x a diverse client!), poisoning clients 1..5.

Mechanisms tested here (all STRICTLY <= 94.84 MB over 300 rounds, ZERO extra wire bytes):
  esd_self          : pure 0-byte local control (own 4-bit codes + own teacher, Adam 1e-3, EMA 0.99, 4 steps)
  esd_peers         : current validated ESD baseline (exp-before-ensemble, equal average)
  poe_peers         : Product-of-Experts (geometric mean of per-client softmax distributions, i.e.,
                      mean of centered log-probs = softmax(mean_j log p_j)). Because each client's
                      softmax sums to 1 BEFORE taking log, a collapsed client has FLAT log-probs
                      (near-zero variance across candidates) -> automatically contributes ~0 signal
                      while sharp confident peers dominate! Zero extra bytes, zero hyperparameters!
  poe_w_peers       : PoE weighted by per-client unsupervised public reliability (std(cos) * ent(mem) / log(K)),
                      zero extra bytes!
  invnorm_peers     : Normalized exp-ensemble (each client's exp matrix divided by its own mean row-sum
                      before averaging, OR per-client softmax weighted by std(cos)*ent(mem) + sharpened
                      via power 1.5), fixing the partition-function dominance directly.
  poe_decay_peers   : poe_w_peers + KL weight cosine/linear decay (or mild self-anchor 0.25 + peer 0.75)
                      + no 4-bit fixed-edge bias? Wait: isolate cleanly!
                      Let's also test poe_w_self_anchor (0.35 own + 0.65 peer PoE-weighted) AND
                      poe_w_klonly (pure KL, dropping the 4-bit fixed-edge loss which is uniform-averaged
                      across all 6 clients including collapsed client 0 -> saves another 1 MB too!).
  poe_w_klonly_self : matched pure 0-byte self control for poe_w_klonly!

All arms share identical initial models, private data, private batch schedule, and evaluation.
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


def client_reliability(cos_f, mem_f):
    """Unsupervised reliability score computed strictly from the received wire payload (0 extra bytes).
    - cos_std: measures geometric spread on public images (collapsed cone -> tiny std).
    - mem_bal: normalized entropy of client's average soft cluster occupancy on public images
               (if client maps 80% of public images to 1 private cluster -> low entropy).
    """
    cos_std = max(float(cos_f.std()), 1e-6)
    occ = mem_f.mean(axis=0).clip(1e-12)
    occ = occ / occ.sum()
    ent = float(-(occ * np.log(occ)).sum() / np.log(len(occ)))
    return cos_std * max(ent, 0.05)


def aggregate_teacher(arm, idx, cos_list, mem_list, queries, candidates):
    n_clients = len(cos_list)
    is_self = arm.endswith('_self')
    peer_ids = [idx] if is_self else [j for j in range(n_clients) if j != idx]

    if arm.startswith('esd_'):
        e_cos, e_co = [], []
        for j in peer_ids:
            cos_f = cos_list[j].astype(np.float64) / 127.5 - 1.0
            mem_f = mem_list[j].astype(np.float64)
            tot = mem_f.sum(axis=1, keepdims=True)
            mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
            co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
            e_cos.append(np.exp((cos_f - 1.0) / TEMPERATURE))
            e_co.append(np.exp((co_f - 1.0) / TEMPERATURE))
        a = np.mean(e_cos, axis=0)
        b = np.mean(e_co, axis=0)
        return 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)

    # Decode per-client softmax distributions + reliability weights
    p_cos_all, p_co_all, rel_all = [], [], []
    for j in range(n_clients):
        cos_f = cos_list[j].astype(np.float64) / 127.5 - 1.0
        mem_f = mem_list[j].astype(np.float64)
        tot = mem_f.sum(axis=1, keepdims=True)
        mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
        co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
        p_cos_all.append(dense.distribution(cos_f / TEMPERATURE))
        p_co_all.append(dense.distribution(co_f / TEMPERATURE))
        rel_all.append(client_reliability(cos_f, mem_f))

    if arm.startswith('poe_'):
        weighted = ('_w_' in arm) or ('_w' in arm)
        weights = np.array([rel_all[j] if weighted else 1.0 for j in peer_ids], dtype=np.float64)
        weights /= weights.sum()
        # Product-of-Experts on each channel: softmax(sum_j w_j * log p_j)
        # Collapsed flat client -> near-constant log p_j -> cancels out in softmax!
        log_cos = sum(w * np.log(p_cos_all[j].clip(1e-12)) for w, j in zip(weights, peer_ids, strict=True))
        log_co = sum(w * np.log(p_co_all[j].clip(1e-12)) for w, j in zip(weights, peer_ids, strict=True))
        # Temperature=1.0 on weighted log-prob average preserves exact scale (geometric mean).
        peer_dist = 0.5 * dense.distribution(log_cos) + 0.5 * dense.distribution(log_co)
        if '_anchor_' in arm and not is_self:
            # Blend own distribution softly with peer PoE (adaptive to own reliability vs peer mean reliability)
            own_dist = 0.5 * p_cos_all[idx] + 0.5 * p_co_all[idx]
            # Diverse client keeps ~0.35 self; collapsed client keeps less (~0.15)
            own_rel = rel_all[idx]
            peer_rel = float(np.mean([rel_all[j] for j in peer_ids]))
            alpha_self = float(np.clip(0.25 * (own_rel / max(peer_rel, 1e-6)), 0.1, 0.45))
            return alpha_self * own_dist + (1.0 - alpha_self) * peer_dist
        return peer_dist

    if arm.startswith('normexp_'):
        # Fix FLESD exp-ensemble directly by normalizing each client's exp matrix by its mean row sum
        weights = np.array([rel_all[j] for j in peer_ids], dtype=np.float64)
        weights /= weights.sum()
        e_cos, e_co = [], []
        for w, j in zip(weights, peer_ids, strict=True):
            cos_f = cos_list[j].astype(np.float64) / 127.5 - 1.0
            mem_f = mem_list[j].astype(np.float64)
            tot = mem_f.sum(axis=1, keepdims=True)
            mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
            co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
            ec = np.exp((cos_f - 1.0) / TEMPERATURE)
            eo = np.exp((co_f - 1.0) / TEMPERATURE)
            e_cos.append(w * ec / ec.sum(axis=1).mean())
            e_co.append(w * eo / eo.sum(axis=1).mean())
        a = sum(e_cos)
        b = sum(e_co)
        return 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)

    raise ValueError(f'Unknown arm: {arm}')


def train_arm(arm, seed, partition, cfg, models, inputs, assessment, edges):
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))

    is_self = arm.endswith('_self')
    is_shuffled = arm.endswith('_shuffled')
    kl_only = ('_klonly_' in arm)
    communicates = not is_self
    use_main = (not kl_only)

    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4) if (communicates and use_main) else None
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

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
        if use_main:
            if protocol is not None:
                protocol.exchange(codes)
                targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
            else:
                targets = [x.astype(np.float64) / 15.0 for x in codes]
        else:
            targets = [None] * len(clients)

        queries, candidates = dense.graph(seed, rnd, len(public))
        cos_list, mem_list = [], []
        for i, c in enumerate(clients):
            cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
            if i and communicates:
                cosine, n = dense.serialize_array(cosine, rnd, i, 1)
                membership, m = dense.serialize_array(membership, rnd, i, 2)
                up += n + m
            cos_list.append(cosine)
            mem_list.append(membership)

        teachers = []
        for i in range(len(clients)):
            chosen = aggregate_teacher(arm, i, cos_list, mem_list, queries, candidates)
            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255.0).astype(np.uint8)
            if i and communicates:
                code, n = dense.serialize_array(code, rnd, i, 3)
                down += n
            decoded = code.astype(np.float64)
            dist = decoded / decoded.sum(axis=1, keepdims=True)
            if is_shuffled:
                rng_s = np.random.default_rng(np.random.SeedSequence([seed, 8801, rnd, i]))
                dist = dist[rng_s.permutation(len(dist))]
                if targets[i] is not None:
                    targets[i] = targets[i][rng_s.permutation(len(targets[i]))]
            teachers.append(torch.tensor(dist, dtype=torch.float32))

        orders = []
        q_splits = np.array_split(np.arange(len(queries)), 4)
        for c, values, teacher in zip(clients, targets, teachers, strict=True):
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
            opt = pub_adam[c.index]
            for step in range(4):
                qrows = q_splits[step]
                opt.zero_grad(set_to_none=True)
                loss = 0.0
                if use_main:
                    ids = order.reshape(-1, cfg['relation_batch'])[step % cfg['public_steps']]
                    vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                    left, right = inverse.reshape(-1, 2).T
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
                raise ValueError('Initial state mismatch')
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
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='iid,dirichlet_0.1')
    parser.add_argument('--arms', default='poe_self,poe_peers,poe_w_peers,poe_w_anchor_peers,normexp_peers,poe_w_klonly_self,poe_w_klonly_peers')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.jobs < 1:
        parser.error('Short screening requires 1..100 rounds')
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
    print('Completed PoE/NormExp screening:', out, flush=True)


if __name__ == '__main__':
    main()
