"""Tier-0 cross-client training budget under the 120 MB wire cap.

Two modes reuse the archived dense-teacher backbone and its serialization ledger
unchanged, so every knob below is local compute or aggregator arithmetic.

heads
    One encoder trajectory, four heads trained from the same private batches:
    native (private pseudo-labels), self_public and peers_baseline (archived
    policy: one step per round, 2,048 pairs, head_lr x public_weights),
    peers_tier0 (every round, head_steps steps, head_pairs pairs, undiscounted
    head_lr). The three public heads share the encoder, the refresh labels and
    the private batches, so the comparison isolates the supervision budget.

dense
    Paired baseline/tier0 encoder runs from one initial state and one edge
    schedule. Only the tier0 arm re-weights the five peer teachers by
    1/sqrt(capacity), smooths each teacher distribution and clips the public
    encoder gradient. Wire shapes and accounting are identical to
    experiments.mnist_dense_teacher.
"""
import argparse
import copy
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.common import batches
from experiments.external_pilot.evaluate import scores
from experiments.external_pilot.prepare import sha, write
from experiments.mnist_cold_start.run import config as cold_config
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_public_cluster_audit.run import affinity
from experiments.mnist_trainable_relations.engine import Client
from experiments.public_scaling.certification import make_matching

OUTPUT = ROOT / 'outputs/tier0_opt'
HEAD_NAMES = ('self_public', 'peers_baseline', 'peers_tier0')
BASELINE_PAIRS = 2048
DEFAULTS = dict(pseudo_period=10, head_steps=1, head_pairs=8192, head_lr=0.0125,
                teacher_smooth=3.0, teacher_weights='capacity', public_clip=1.0,
                rounds=300, min_bytes=0, max_bytes=120_000_000)


def smooth_distribution(probabilities, temperature):
    """Soften a row-normalised teacher distribution; 1.0 or less is a no-op."""
    if not temperature or temperature <= 1.0:
        return probabilities
    values = np.log(np.clip(probabilities, 1e-12, 1.0)) / temperature
    values -= values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=1, keepdims=True)


def pair_indices(samples):
    left, right = np.triu_indices(samples, 1)
    return left, right


def sample_pairs(rng, left, right, count):
    if count >= len(left):
        return left, right
    ids = rng.choice(len(left), size=count, replace=False)
    return left[ids], right[ids]


def train_head(head, optimizer, features, labels, left, right):
    target = labels[left] == labels[right]
    if not target.any() or target.all():
        return None
    optimizer.zero_grad(set_to_none=True)
    probabilities = head(features).softmax(dim=1)
    agreement = (probabilities[left] * probabilities[right]).sum(dim=1).clamp(1e-7, 1 - 1e-7)
    loss = .5 * (-agreement[target].log().mean() - (1 - agreement[~target]).log().mean())
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def head_metrics(point, names):
    rows = {}
    for name, key in names:
        values = [c[key]['acc'] for c in point['clients']]
        rows[name + '_acc'] = float(np.mean(values))
        rows[name + '_worst_acc'] = float(min(values))
    return rows


def heads_case(args):
    seed, partition, cfg, data_dir, smoke, output, manifest_hash, opt = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, smoke)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        clients, matrices = [], []
        pseudo = None
        extra_up = extra_down = 0
        call_count = 0
        current_round = [0]
        original_client, original_encode = dense.Client, dense.encode_teacher
        original_step = torch.optim.SGD.step

        class FourHeads(Client):
            def __init__(self, model, private, config, index):
                super().__init__(model, private, config, index)
                self.extra = [copy.deepcopy(self.head) for _ in range(len(HEAD_NAMES))]
                self.extra_optimizers = [torch.optim.SGD(h.parameters(), lr=config['head_lr'])
                                         for h in self.extra]
                weight = config['public_weights'][index]
                # Archived public heads keep head_lr x public_weights; the tier0 head
                # is undiscounted so capacity weights no longer throttle it.
                self.public_optimizers = [
                    torch.optim.SGD(self.extra[0].parameters(), lr=config['head_lr'] * weight),
                    torch.optim.SGD(self.extra[1].parameters(), lr=config['head_lr'] * weight),
                    torch.optim.SGD(self.extra[2].parameters(), lr=opt['head_lr']),
                ]
                self._private_batch = None
                clients.append(self)

            def evaluate(self, private, evaluation):
                result = super().evaluate(private, evaluation)
                with torch.no_grad():
                    features = self.model.encode(evaluation['test'])
                    for name, head in zip(HEAD_NAMES, self.extra, strict=True):
                        labels = head(features).argmax(dim=1).numpy()
                        result[name] = scores(evaluation['truth'].numpy(), labels, self.cfg['classes'])
                return result

        def patched_step(optimizer, *arguments, **keywords):
            for c in clients:
                if optimizer is c.head_optimizer and c._private_batch is not None:
                    features, labels = c._private_batch
                    for head, head_optimizer in zip(c.extra, c.extra_optimizers, strict=True):
                        head_optimizer.zero_grad(set_to_none=True)
                        F.cross_entropy(head(features), labels).backward()
                        original_step(head_optimizer)

            return original_step(optimizer, *arguments, **keywords)

        original_update = FourHeads.update_private

        def update_private(c, private, order):
            iterator = iter(list(order))

            def capture(_module, arguments):
                ids = next(iterator)
                c._private_batch = (arguments[0].detach(), c.pseudo[ids])

            handle = c.head.register_forward_pre_hook(capture)
            try:
                return original_update(c, private, batches(
                    len(private), cfg['ae_batch_size'],
                    np.random.SeedSequence([seed, 1610, c.index, current_round[0]])))
            finally:
                handle.remove()

        def round_update(c, private, order):
            if c.index == 0:
                current_round[0] += 1
            return update_private(c, private, order)

        def teacher_hook(client, public, fit, queries, candidates):
            nonlocal pseudo, extra_up, extra_down, call_count
            answer = original_encode(client, public, fit, queries, candidates)
            call_count += 1
            rnd = (call_count - 1) // len(cfg['widths']) + 1
            refresh = (rnd - 1) % opt['pseudo_period'] == 0
            if refresh:
                count = len(public)
                indices = np.arange(count)
                cosine, membership = original_encode(client, public, fit, indices,
                                                     np.broadcast_to(indices, (count, count)))
                if client.index:
                    triangular, size = dense.serialize_array(
                        cosine[np.triu_indices(count, 1)], rnd, client.index, 4)
                    extra_up += size
                    cosine = cosine.copy()
                    cosine[np.triu_indices(count, 1)] = triangular
                    cosine[(np.triu_indices(count, 1)[1], np.triu_indices(count, 1)[0])] = triangular
                matrices.append(affinity(cosine, membership))
                if len(matrices) == len(clients):
                    pseudo = []
                    for i in range(len(clients)):
                        other = np.mean([m for j, m in enumerate(matrices) if i != j], axis=0)
                        pair = []
                        for matrix in (matrices[i], other):
                            labels = SpectralClustering(
                                n_clusters=cfg['classes'], affinity='precomputed',
                                assign_labels='kmeans', n_init=10,
                                random_state=seed + i).fit_predict(matrix).astype(np.uint8)
                            pair.append(labels)
                        if i:
                            pair[1], size = dense.serialize_array(pair[1], rnd, i, 5)
                            extra_down += size
                        pseudo.append(pair)
                    matrices.clear()
            if client.index == len(clients) - 1 and pseudo is not None:
                count = len(public)
                left, right = pair_indices(count)
                features = {}
                for c in clients:
                    with torch.no_grad():
                        features[c.index] = c.model.encode(public).detach()
                # Archived policy, reproduced exactly for the two baseline heads:
                # one step per round (not per refresh), 2,048 pairs, head_lr x weights.
                rng = np.random.default_rng(np.random.SeedSequence([seed, 4824, rnd]))
                left_ids, right_ids = sample_pairs(rng, left, right, BASELINE_PAIRS)
                for c in clients:
                    for k in (0, 1):
                        train_head(c.extra[k], c.public_optimizers[k], features[c.index],
                                   pseudo[c.index][k], left_ids, right_ids)
                for step in range(opt['head_steps']):
                    rng = np.random.default_rng(np.random.SeedSequence([seed, 9100, step, rnd]))
                    left_ids, right_ids = sample_pairs(rng, left, right, opt['head_pairs'])
                    for c in clients:
                        train_head(c.extra[2], c.public_optimizers[2], features[c.index],
                                   pseudo[c.index][1], left_ids, right_ids)
            return answer

        FourHeads.update_private = round_update
        dense.Client, dense.encode_teacher = FourHeads, teacher_hook
        torch.optim.SGD.step = patched_step
        try:
            run = dense.train(dict(seed=seed, partition=partition, scope='peers'), cfg, models,
                              inputs, assessment, make_matching(cfg['public_size'], seed))
        finally:
            dense.Client, dense.encode_teacher = original_client, original_encode
            torch.optim.SGD.step = original_step
        run.update(provenance=provenance, manifest_sha256=manifest_hash, extra_up=extra_up,
                   extra_down=extra_down,
                   total_bytes=run['traffic']['total_bytes'] + extra_up + extra_down)
        if not smoke and not opt['min_bytes'] <= run['total_bytes'] < opt['max_bytes']:
            raise ValueError('Communication budget violated: ' + str(run['total_bytes']) + ' bytes')
        path = output / 'runs' / ('heads_' + str(seed) + '_' + partition + '.json')
        write(path, run)
        names = [('native', 'native')] + [(n, n) for n in HEAD_NAMES]
        rows = []
        for point in run['evaluations']:
            row = dict(seed=seed, partition=partition, round=point['round'])
            row.update(head_metrics(point, names))
            row['total_bytes'] = run['total_bytes']
            row['tier0_minus_baseline_pp'] = 100 * (row['peers_tier0_acc'] - row['peers_baseline_acc'])
            row['tier0_minus_native_pp'] = 100 * (row['peers_tier0_acc'] - row['native_acc'])
            rows.append(row)
        return rows, {path.name: sha(path)}


def dense_case(args):
    seed, partition, cfg, data_dir, smoke, output, manifest_hash, opt = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, smoke)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        capacities = np.asarray(cfg['capacities'], dtype=np.float64)
        weights = 1 / np.sqrt(capacities)
        weights = weights / weights.mean()
        counter = [0]
        original_client, original_wire = dense.Client, dense.teacher_from_wire
        original_step = torch.optim.SGD.step

        class Clipped(Client):
            def __init__(self, model, private, config, index):
                super().__init__(model, private, config, index)
                self.public_optimizer._tier0_clip = opt['public_clip']

        def wire(cosine, membership, queries, candidates):
            distribution = original_wire(cosine, membership, queries, candidates)
            index = counter[0] % len(capacities)
            counter[0] += 1
            distribution = smooth_distribution(distribution, opt['teacher_smooth'])
            if opt['teacher_weights'] == 'capacity':
                # Row normalisation after the mean cancels both the 1/clients factor
                # and this row-independent scale, leaving a weighted average.
                distribution = distribution * weights[index]
            return distribution

        def step(optimizer, *arguments, **keywords):
            clip = getattr(optimizer, '_tier0_clip', 0)
            if clip:
                params = [p for group in optimizer.param_groups
                          for p in group['params'] if p.grad is not None]
                if params:
                    torch.nn.utils.clip_grad_norm_(params, clip)
            return original_step(optimizer, *arguments, **keywords)

        case = dict(seed=seed, partition=partition, scope='peers')
        runs = {'baseline': dense.train(case, cfg, models, inputs, assessment, edges)}
        dense.Client, dense.teacher_from_wire, torch.optim.SGD.step = Clipped, wire, step
        try:
            runs['tier0'] = dense.train(case, cfg, models, inputs, assessment, edges)
        finally:
            dense.Client, dense.teacher_from_wire, torch.optim.SGD.step = (
                original_client, original_wire, original_step)
        if runs['baseline']['initial'] != runs['tier0']['initial']:
            raise ValueError('Paired initial states differ')
        if [r['schedule'] for r in runs['baseline']['rows']] != [r['schedule'] for r in runs['tier0']['rows']]:
            raise ValueError('Paired public schedules differ')
        rows = []
        base_point = runs['baseline']['evaluations'][-1]
        tier_point = runs['tier0']['evaluations'][-1]
        for metric in ('encoder', 'native'):
            before = [c[metric]['acc'] for c in base_point['clients']]
            after = [c[metric]['acc'] for c in tier_point['clients']]
            rows.append(dict(seed=seed, partition=partition, round=base_point['round'],
                             metric=metric, baseline_acc=float(np.mean(before)),
                             tier0_acc=float(np.mean(after)),
                             gain_pp=float(100 * (np.mean(after) - np.mean(before))),
                             baseline_worst=float(min(before)), tier0_worst=float(min(after)),
                             baseline_bytes=runs['baseline']['traffic']['total_bytes'],
                             tier0_bytes=runs['tier0']['traffic']['total_bytes']))
        for name, run in runs.items():
            if not smoke and not opt['min_bytes'] <= run['traffic']['total_bytes'] < opt['max_bytes']:
                raise ValueError(name + ' traffic outside budget: '
                                 + str(run['traffic']['total_bytes']))
        path = output / 'runs' / ('dense_' + str(seed) + '_' + partition + '.json')
        write(path, dict(case=case, provenance=provenance, manifest_sha256=manifest_hash,
                         traffic={k: v['traffic'] for k, v in runs.items()},
                         evaluations={k: v['evaluations'] for k, v in runs.items()},
                         trajectories={k: v['rows'] for k, v in runs.items()},
                         rounds=len(runs['baseline']['rows']),
                         initial={k: v['initial'] for k, v in runs.items()}))
        return rows, {path.name: sha(path)}


def configs(opt, smoke, seeds):
    rounds = 2 if smoke else opt['rounds']
    return {str(seed): dict(cold_config(seed, smoke), public_encoder_lr=.1, rounds=rounds)
            for seed in seeds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('heads', 'dense'), default='heads')
    parser.add_argument('--preset', choices=('smoke', 'full'), default='full')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='iid,dirichlet_0.1')
    parser.add_argument('--pseudo-period', type=int)
    parser.add_argument('--head-steps', type=int)
    parser.add_argument('--head-pairs', type=int)
    parser.add_argument('--head-lr', type=float)
    parser.add_argument('--teacher-smooth', type=float)
    parser.add_argument('--teacher-weights', choices=('capacity', 'uniform'))
    parser.add_argument('--public-clip', type=float)
    parser.add_argument('--min-bytes', type=int)
    parser.add_argument('--max-bytes', type=int)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    smoke = args.preset == 'smoke'
    pairs = (('rounds', args.rounds), ('pseudo_period', args.pseudo_period),
             ('head_steps', args.head_steps), ('head_pairs', args.head_pairs),
             ('head_lr', args.head_lr), ('teacher_smooth', args.teacher_smooth),
             ('teacher_weights', args.teacher_weights), ('public_clip', args.public_clip),
             ('min_bytes', args.min_bytes), ('max_bytes', args.max_bytes))
    opt = dict(DEFAULTS, **{key: value for key, value in pairs if value is not None})
    out = (args.output or OUTPUT / (args.mode + '_' + args.preset)).resolve()
    data_dir = args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out):
        parser.error('Output and data paths must be separate')
    if out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty')
    seeds = [int(value) for value in args.seeds.split(',')]
    partitions = [value for value in args.partitions.split(',') if value]
    if not seeds or not partitions or len(set(seeds)) != len(seeds) or len(set(partitions)) != len(partitions):
        parser.error('Seeds and partitions must be nonempty and unique')
    if any(p not in ('iid', 'dirichlet_0.1') for p in partitions):
        parser.error('Supported partitions: iid,dirichlet_0.1')
    if any(opt[k] < 1 for k in ('rounds', 'pseudo_period', 'head_pairs')) or opt['head_steps'] < 0:
        parser.error('Rounds, period and pairs must be positive; steps must be nonnegative')
    if not np.isfinite(opt['head_lr']) or opt['head_lr'] <= 0:
        parser.error('Head learning rate must be finite and positive')
    if not np.isfinite(opt['teacher_smooth']) or opt['teacher_smooth'] < 1:
        parser.error('Teacher smoothing temperature must be finite and at least 1')
    if not np.isfinite(opt['public_clip']) or opt['public_clip'] < 0:
        parser.error('Public clipping must be finite and nonnegative')
    if not 0 <= opt['min_bytes'] < opt['max_bytes']:
        parser.error('Require 0 <= min-bytes < max-bytes')
    cfgs = configs(opt, smoke, seeds)
    manifest = dict(mode=args.mode, preset=args.preset, options=opt, configs=cfgs,
                    source_sha256=sha(Path(__file__)),
                    dense_sha256=sha(Path(dense.__file__)), data_dir=str(data_dir),
                    selected_seeds=seeds, selected_partitions=partitions,
                    budget_scope='per trajectory; max_bytes is exclusive',
                    heads={n: ('archived policy: one step per round, 2048 pairs, '
                               'head_lr x public_weights') if n != 'peers_tier0' else
                           'every round, head_steps x head_pairs, undiscounted head_lr'
                           for n in HEAD_NAMES})
    write(out / 'manifest.json', manifest)
    cases = [(seed, partition, cfgs[str(seed)], data_dir, smoke, out,
              sha(out / 'manifest.json'), opt)
             for seed, partition in itertools.product(seeds, partitions)]
    worker = heads_case if args.mode == 'heads' else dense_case
    if args.jobs == 1:
        dense.configure_threads()
        results = [worker(case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)),
                                 initializer=dense.configure_threads) as pool:
            results = list(pool.map(worker, cases))
    rows, receipts = [], {}
    for group, hashes in results:
        rows.extend(group)
        receipts.update(hashes)
    save_csv(out / (args.mode + '.csv'), rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=sha(out / 'manifest.json'), runs=receipts,
                                       report_sha256=sha(out / (args.mode + '.csv'))))
    print('Finished ' + str(len(receipts)) + ' cases in ' + str(out), flush=True)


if __name__ == '__main__':
    main()
