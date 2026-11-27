"""Paired dense public-relation distillation with a serialized traffic ledger."""

import argparse
import itertools
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import PARTITIONS, SEEDS, config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_soft_teacher.run import soft_codes, distances, accuracy, configure_threads
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

OUTPUT = ROOT / 'outputs/mnist_dense_teacher'
TEMPERATURE = 0.1


def graph(seed, rnd, count, candidate_width=112):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 4823, rnd]))
    order = rng.permutation(count)
    half = count // 2
    queries, pool = order[:half], order[half:]
    width = min(candidate_width, half)
    offsets = rng.permutation(half)[:width]
    candidates = pool[(np.arange(half)[:, None] + offsets) % half]
    return queries, candidates


def distribution(values):
    values = values - values.max(axis=1, keepdims=True)
    values = np.exp(values)
    return values / values.sum(axis=1, keepdims=True)


@torch.no_grad()
def encode_teacher(client, public, fit, queries, candidates):
    z = client.model.encode(public).cpu().numpy().astype(np.float64)
    cosine = np.sum(z[queries, None] * z[candidates], axis=2).clip(-1, 1)
    cosine_bytes = np.rint((cosine + 1) * 127.5).astype(np.uint8)
    centers, temperature = fit
    squared = distances(z, centers)
    membership = distribution(-squared / temperature)
    membership_bytes = np.rint(membership * 255).astype(np.uint8)
    return cosine_bytes, membership_bytes


def teacher_from_wire(cosine, membership, queries, candidates):
    cosine = cosine.astype(np.float64) / 127.5 - 1
    membership = membership.astype(np.float64)
    totals = membership.sum(axis=1, keepdims=True)
    membership = np.divide(membership, totals, out=np.full_like(membership, 1 / membership.shape[1]), where=totals != 0)
    co = np.sum(membership[queries, None] * membership[candidates], axis=2)
    return .5 * distribution(cosine / TEMPERATURE) + .5 * distribution(co / TEMPERATURE)


def serialize_array(array, rnd, client, kind):
    header = struct.pack('<4sIHHI', b'DENS', rnd, client, kind, array.size)
    packet = header + np.ascontiguousarray(array, dtype=np.uint8).tobytes()
    if len(packet) != 16 + array.size:
        raise ValueError('Invalid packet size')
    return np.frombuffer(packet, dtype=np.uint8, offset=16).reshape(array.shape).copy(), len(packet)


def train(case, cfg, models, inputs, assessment, edges):
    seed = case['seed']
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4)
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]), decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

    def traffic():
        base = traffic_snapshot(protocol)
        return dict(up_bytes=base['up_bytes'] + up, down_bytes=base['down_bytes'] + down,
                    total_bytes=base['total_bytes'] + up + down, dense_up_bytes=up, dense_down_bytes=down)

    def evaluate(rnd):
        evaluations.append(dict(round=rnd, clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
                                traffic=traffic()))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'], np.random.SeedSequence([seed, 1610, c.index, rnd])))
        codes = []
        for c, x in zip(clients, private, strict=True):
            fits[c.index], code = soft_codes(c, x, public, edges, None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
            codes.append(code)
        protocol.exchange(codes)
        targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
        queries, candidates = graph(seed, rnd, len(public))
        teacher_scores = []
        for i, c in enumerate(clients):
            cosine, membership = encode_teacher(c, public, fits[i], queries, candidates)
            if i:
                cosine, n = serialize_array(cosine, rnd, i, 1)
                membership, m = serialize_array(membership, rnd, i, 2)
                up += n + m
            teacher_scores.append(teacher_from_wire(cosine, membership, queries, candidates))
        teachers = []
        for i in range(len(clients)):
            chosen = teacher_scores[i] if case['scope'] == 'self' else np.mean([v for j, v in enumerate(teacher_scores) if j != i], axis=0)
            # A row-scaled score preserves small probabilities under 8-bit quantization.
            code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255).astype(np.uint8)
            if i:
                code, n = serialize_array(code, rnd, i, 3)
                down += n
            decoded = code.astype(np.float64)
            teachers.append(torch.tensor(decoded / decoded.sum(axis=1, keepdims=True), dtype=torch.float32))
        orders = []
        for c, values, teacher in zip(clients, targets, teachers, strict=True):
            order = selected_edges(spec, seed, c.index, rnd)
            orders.append(order)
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
                if not torch.isfinite(loss):
                    raise ValueError('Non-finite loss')
                loss.backward()
                c.public_optimizer.step()
        rows.append(dict(round=rnd, schedule=schedule_digest(orders), traffic=traffic()))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {case['partition']} {case['scope']} {rnd}/{cfg['rounds']}", flush=True)
    return dict(case=case, initial=initial, rows=rows, evaluations=evaluations, traffic=traffic())


def run_group(seed, partition, cfg, data_dir, smoke, out, manifest_hash, resume):
    with threadpool_limits(1):
        data = load_images(data_dir, False, smoke)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        runs = {}
        for scope in ('self', 'peers'):
            case = dict(seed=seed, partition=partition, scope=scope)
            path = out / 'runs' / f'{seed}_{partition}_{scope}.json'
            receipt = path.with_suffix('.sha256.json')
            if resume and path.exists() and receipt.exists():
                if read(receipt)['sha256'] != sha(path):
                    raise ValueError('Run checksum mismatch')
                result = read(path)
                if result['manifest_sha256'] != manifest_hash or result['provenance'] != provenance:
                    raise ValueError('Run provenance mismatch')
            else:
                result = train(case, cfg, models, inputs, assessment, edges)
                result.update(provenance=provenance, manifest_sha256=manifest_hash)
                write(path, result)
                write(receipt, {'sha256': sha(path)})
            runs[scope] = result
        if runs['self']['initial'] != runs['peers']['initial'] or [x['schedule'] for x in runs['self']['rows']] != [x['schedule'] for x in runs['peers']['rows']]:
            raise ValueError('Paired initial state or schedule mismatch')
        if not smoke and not 80_000_000 <= runs['peers']['traffic']['total_bytes'] <= 120_000_000:
            raise ValueError('Peer traffic outside requested range')
        result_rows = []
        for a, b in zip(runs['self']['evaluations'], runs['peers']['evaluations'], strict=True):
            if a['round'] != b['round']:
                raise ValueError('Checkpoint mismatch')
            acc_a, worst_a = accuracy(a)
            acc_b, worst_b = accuracy(b)
            result_rows.append(dict(seed=seed, partition=partition, round=a['round'], self_acc=acc_a,
                                    peers_acc=acc_b, gain_pp=acc_b-acc_a, self_worst=worst_a,
                                    peers_worst=worst_b, **{f'peers_{k}': v for k, v in b['traffic'].items()}))
        return result_rows, {f'{seed}_{partition}_{s}.json': sha(out / 'runs' / f'{seed}_{partition}_{s}.json') for s in runs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=('smoke', 'full'), default='full')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    smoke = args.preset == 'smoke'
    out = (args.output or OUTPUT / f'results_{args.preset}').resolve()
    data_dir = args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out):
        parser.error('Output and data directories must be separate')
    configs = {str(s): dict(config(s, smoke), public_encoder_lr=.1) for s in SEEDS}
    if smoke:
        for cfg in configs.values():
            cfg['rounds'] = 2
    manifest = dict(preset=args.preset, configs=configs, source_sha256=sha(Path(__file__)),
                    temperature=TEMPERATURE, candidates=112, teacher_mix=[.5, .5], data_dir=str(data_dir))
    marker = out / 'manifest.json'
    if marker.exists():
        if not args.resume or read(marker) != manifest:
            parser.error('Use --resume with matching configuration or choose a new output')
    else:
        if out.exists() and any(out.iterdir()):
            parser.error('Output directory must be empty')
        write(marker, manifest)
    cases = [(s, p, configs[str(s)], data_dir, smoke, out, sha(marker), args.resume) for s, p in itertools.product(SEEDS, PARTITIONS)]
    if args.jobs == 1:
        configure_threads()
        results = [run_group(*case) for case in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)), initializer=configure_threads) as pool:
            results = list(pool.map(run_case, cases))
    records, receipts = [], {}
    for rows, hashes in results:
        records.extend(rows)
        receipts.update(hashes)
    save_csv(out / 'paired.csv', records, list(records[0]))
    write(out / 'completed.json', dict(manifest_sha256=sha(marker), runs=receipts, paired_sha256=sha(out / 'paired.csv')))
    print(f'Finished {len(receipts)} trajectories in {out}', flush=True)


def run_case(case):
    return run_group(*case)


if __name__ == '__main__':
    main()

