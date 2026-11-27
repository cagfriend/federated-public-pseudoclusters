"""Short-run test of geometry-pure + quality-weighted + entropy-regularized FLESD distillation.

Hypothesis:
In qflesd50_ablation, 1502 dirichlet_0.1 dropped because:
(1) Co-membership from extreme non-IID private KMeans (e.g. client 0 has 98.4% digit 0!)
    assigns meaningless private-subcluster co-memberships to the other 9 digits on public data.
(2) Even in cosine space, client 0 (trained on 98.4% digit 0) collapses other digits onto
    a narrow cone, so its unnormalized exp(cos/0.1) is HUGE (high cosine for everything!) and
    DOMINATES the FLESD exp-ensemble average!
    CHECK THIS: When a collapsed client maps all public images near the same vector, cos_ij ~ 0.98
    for ALL pairs -> exp((cos-1)/0.1) ~ 0.82 everywhere, whereas a diverse client has cos_ij ~ 0.5
    -> exp((cos-1)/0.1) ~ 0.007! So in FLESD exp-before-ensemble, a COLLAPSED non-IID client gets
    100x HIGHER WEIGHT than a diverse client!!

WHAT A CATCH! Let's verify and fix this mathematically:
1. Per-client row-standardized / softmax-normalized geometry (or z-scored cosine per client)
   prevents a collapsed client with uniformly high cosine from dominating the ensemble!
2. Even better: weight each peer teacher by its **unsupervised discriminability** on the public set:
   - Specifically, a collapsed client has LOW variance / HIGH mean pairwise cosine (or LOW spectral gap
     / LOW entropy of cluster assignments / HIGH mean off-diagonal cosine) on the 512 public samples!
   - Weight client j by: w_j = std(cosine_j) (or 1 - mean(cosine_j)), computed strictly from the
     received wire payload (0 extra bytes!) so collapsed single-class clients are automatically
     down-weighted while diverse clients are up-weighted!
3. Drop the noisy private-KMeans co-membership term (or test cos-only vs cos+co) AND drop the
   redundant 4-bit private-KMeans fixed edge loss in the KL branch!
4. Add a simple local representation uniformity / anti-collapse term on public features (or
   KL-to-peers + InfoNCE/uniformity) while keeping Adam(lr=0.001) + momentum keys.
5. Also test: direct public-head supervision (e.g. training the client's linear head or a
   separate linear cluster head via cross-client teacher distribution / Sinkhorn-Knopp SwAV-style
   online equipartitioning!)

Let's test this cleanly in a 50-round 4-case controlled ablation with strict pure-self (0 bytes)
and local_only controls!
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


def build_teacher(arm, cos_list, mem_list, queries, candidates, client_idx):
    """Build target distribution for client_idx from wire-decoded arrays (0 extra bytes).

    cos_list[j]: uint8 (256, 112), decoded cos in [-1, 1]
    mem_list[j]: uint8 (512, 10)
    """
    is_self = arm.endswith('_self')
    contributors = [client_idx] if is_self else [j for j in range(len(cos_list)) if j != client_idx]

    if arm.startswith('zcos_'):
        # Per-client standardized cosine (removes collapsed-cone high-cosine bias!)
        # Weighted by peer's unsupervised public cosine std (discriminability), 0 extra bytes!
        use_std_weight = ('_w_' in arm)
        use_co = ('_co_' in arm)
        dists = []
        weights = []
        for j in contributors:
            cos_j = cos_list[j].astype(np.float64) / 127.5 - 1.0
            mu = cos_j.mean()
            sd = max(float(cos_j.std()), 1e-6)
            # Row-wise standardized logits: temperature calibrated to unit std (tau_z = 0.5 -> sharp but smooth)
            z_cos = (cos_j - mu) / sd
            p_cos = dense.distribution(z_cos / 0.5)
            if use_co:
                mem_j = mem_list[j].astype(np.float64)
                tot = mem_j.sum(axis=1, keepdims=True)
                mem_j = np.divide(mem_j, tot, out=np.full_like(mem_j, 1.0 / mem_j.shape[1]), where=tot != 0)
                co_j = (mem_j[queries, None] * mem_j[candidates]).sum(axis=2)
                p_j = 0.5 * p_cos + 0.5 * dense.distribution(co_j / TEMPERATURE)
            else:
                p_j = p_cos
            dists.append(p_j)
            # A collapsed single-class client has tiny std on public cosines; a diverse client has larger std.
            weights.append(sd if use_std_weight else 1.0)
        w = np.asarray(weights, dtype=np.float64)
        w /= w.sum()
        return sum(wj * dj for wj, dj in zip(w, dists, strict=True))

    if arm.startswith('softmean_'):
        # Standard per-client softmax(cos/0.1), cosine-only, weighted by peer std
        dists, weights = [], []
        for j in contributors:
            cos_j = cos_list[j].astype(np.float64) / 127.5 - 1.0
            sd = max(float(cos_j.std()), 1e-6)
            dists.append(dense.distribution(cos_j / TEMPERATURE))
            weights.append(sd)
        w = np.asarray(weights, dtype=np.float64)
        w /= w.sum()
        return sum(wj * dj for wj, dj in zip(w, dists, strict=True))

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
    communicates = not is_self
    use_co = ('_co_' in arm)
    use_unif = ('_unif_' in arm)

    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

    pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=0.001) for c in clients]
    mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]

    def traffic():
        return dict(up_bytes=up, down_bytes=down, total_bytes=up + down)

    def evaluate(rnd):
        evaluations.append(dict(round=rnd,
                                clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
                                traffic=traffic()))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'],
                                        np.random.SeedSequence([seed, 1610, c.index, rnd])))

        if use_co:
            for c, x in zip(clients, private, strict=True):
                fits[c.index], _ = soft_codes(c, x, public, edges,
                                              None if (rnd - 1) % 5 == 0 else fits[c.index], 15)

        queries, candidates = dense.graph(seed, rnd, len(public))
        cos_list, mem_list = [], []
        for i, c in enumerate(clients):
            with torch.no_grad():
                z = c.model.encode(public).cpu().numpy().astype(np.float64)
                cos = np.sum(z[queries, None] * z[candidates], axis=2).clip(-1, 1)
                cos_b = np.rint((cos + 1.0) * 127.5).astype(np.uint8)
                if use_co:
                    centers, temp = fits[i]
                    sq = dense.distances(z, centers)
                    mem = dense.distribution(-sq / temp)
                    mem_b = np.rint(mem * 255.0).astype(np.uint8)
                else:
                    mem_b = None
            if i and communicates:
                cos_b, nb = dense.serialize_array(cos_b, rnd, i, 1)
                up += nb
                if use_co:
                    mem_b, mb = dense.serialize_array(mem_b, rnd, i, 2)
                    up += mb
            cos_list.append(cos_b)
            mem_list.append(mem_b)

        teachers = []
        for i in range(len(clients)):
            chosen = build_teacher(arm, cos_list, mem_list, queries, candidates, i)
            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255.0).astype(np.uint8)
            if i and communicates:
                code, nb = dense.serialize_array(code, rnd, i, 3)
                down += nb
            decoded = code.astype(np.float64)
            dist = decoded / decoded.sum(axis=1, keepdims=True)
            if is_shuffled:
                rng_s = np.random.default_rng(np.random.SeedSequence([seed, 8801, rnd, i]))
                dist = dist[rng_s.permutation(len(dist))]
            teachers.append(torch.tensor(dist, dtype=torch.float32))

        q_splits = np.array_split(np.arange(len(queries)), 4)
        for c, teacher in zip(clients, teachers, strict=True):
            opt = pub_adam[c.index]
            for step in range(4):
                qrows = q_splits[step]
                all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                opt.zero_grad(set_to_none=True)
                z = c.model.encode(public[all_ids])
                qindex = np.searchsorted(all_ids, queries[qrows])
                cindex = np.searchsorted(all_ids, candidates[qrows])
                with torch.no_grad():
                    for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                        p_m.mul_(0.99).add_(p_s, alpha=0.01)
                    z_k = mom_enc[c.index](public[all_ids])
                logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                loss = F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                if use_unif:
                    # Mild Wang-Isola uniformity on query representations to prevent cone collapse
                    zq = z[qindex]
                    sq_d = (2.0 - 2.0 * (zq @ zq.T)).clamp(min=0.0)
                    mask = ~torch.eye(len(zq), dtype=torch.bool)
                    loss = loss + 0.1 * torch.log(torch.exp(-2.0 * sq_d[mask]).mean() + 1e-8)
                loss.backward()
                opt.step()

        if traffic()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {traffic()['total_bytes']}")
        rows.append(dict(round=rnd, traffic=traffic()))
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
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='iid,dirichlet_0.1')
    parser.add_argument('--arms', default='zcos_w_self,zcos_w_peers,zcos_w_shuffled,zcos_w_unif_self,zcos_w_unif_peers,softmean_w_self,softmean_w_peers')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.jobs < 1:
        parser.error('Short run requires 1..100 rounds')
    arms = args.arms.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]
    parts = args.partitions.split(',')
    out, data_dir = args.output.resolve(), args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out) or (out.exists() and any(out.iterdir())):
        parser.error('Use a new empty output separate from data')
    manifest = dict(options=vars(args) | dict(output=str(out), data_dir=str(data_dir)),
                    source_sha256=sha(Path(__file__)),
                    projected_300r_bytes=300 * 5 * 2 * (256 * 112 + 16))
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
    print('Completed zcos distillation screening:', out, flush=True)


if __name__ == '__main__':
    main()
