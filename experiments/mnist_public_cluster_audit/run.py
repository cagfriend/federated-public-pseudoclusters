"""Replay dense-teacher trajectories and audit public pseudo-cluster quality."""

import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from threadpoolctl import threadpool_limits

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.public_scaling.certification import make_matching

OUTPUT = ROOT / 'outputs/mnist_public_cluster_audit'
REFERENCE = ROOT / 'outputs/mnist_dense_teacher/results_full'


def affinity(cosine, membership):
    scores = cosine.astype(np.float64) / 127.5 - 1
    membership = membership.astype(np.float64)
    total = membership.sum(axis=1, keepdims=True)
    membership = np.divide(membership, total, out=np.full_like(membership, 1 / membership.shape[1]), where=total != 0)
    co = membership @ membership.T
    # Use the dense teacher's row distributions, symmetrized for spectral clustering.
    np.fill_diagonal(scores, -1e9)
    np.fill_diagonal(co, -1e9)
    graph = .5 * dense.distribution(scores / dense.TEMPERATURE) + .5 * dense.distribution(co / dense.TEMPERATURE)
    graph = (graph + graph.T) / 2
    np.fill_diagonal(graph, 0)
    return graph


def run_case(args):
    seed, partition, cfg, data_dir, smoke, out, reference = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, smoke)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        public_labels = data[1][provenance['ids']['public']].numpy()
        edges = make_matching(cfg['public_size'], seed)
        original = dense.encode_teacher
        snapshots = []
        pending = []
        call_count = 0
        checkpoints = {1, 2} if smoke else {10, 100, 250}

        def capture(client, public, fit, queries, candidates):
            nonlocal call_count
            result = original(client, public, fit, queries, candidates)
            call_count += 1
            rnd = (call_count - 1) // len(cfg['widths']) + 1
            if rnd in checkpoints:
                count = len(public)
                all_queries = np.arange(count)
                all_candidates = np.broadcast_to(all_queries, (count, count))
                cosine, membership = original(client, public, fit, all_queries, all_candidates)
                pending.append(affinity(cosine, membership))
                if len(pending) == len(cfg['widths']):
                    for i, own in enumerate(pending):
                        peers = np.mean([matrix for j, matrix in enumerate(pending) if j != i], axis=0)
                        for scope, matrix in (('self', own), ('peers', peers)):
                            labels = SpectralClustering(n_clusters=cfg['classes'], affinity='precomputed',
                                assign_labels='kmeans', n_init=10, random_state=seed + i).fit_predict(matrix)
                            sizes = np.bincount(labels, minlength=cfg['classes'])
                            snapshots.append(dict(seed=seed, partition=partition, round=rnd, client=i,
                                scope=scope, ari=adjusted_rand_score(public_labels, labels),
                                nmi=normalized_mutual_info_score(public_labels, labels),
                                largest=float(sizes.max() / len(labels)), sizes=sizes.tolist()))
                    pending.clear()
            return result

        dense.encode_teacher = capture
        try:
            run = dense.train(dict(seed=seed, partition=partition, scope='peers'),
                              cfg, models, inputs, assessment, edges)
        finally:
            dense.encode_teacher = original
        if reference:
            path = REFERENCE / 'runs' / f'{seed}_{partition}_peers.json'
            if sha(path) != reference['runs'][path.name]:
                raise ValueError('Reference checksum mismatch')
            old = read(path)
            if old['provenance'] != provenance or old['initial'] != run['initial']:
                raise ValueError('Reference initial inputs differ')
            prior = {p['round']: p for p in old['evaluations']}
            for point in run['evaluations']:
                if point != prior[point['round']]:
                    raise ValueError(f"Replay differs at round {point['round']}")
            if run['rows'] != old['rows'][:cfg['rounds']]:
                raise ValueError('Replay schedule or traffic differs')
        path = out / 'runs' / f'{seed}_{partition}.json'
        write(path, dict(snapshots=snapshots, replay_verified=bool(reference), provenance=provenance,
                         reference_sha256=sha(REFERENCE / 'runs' / f'{seed}_{partition}_peers.json') if reference else None))
        return snapshots, {path.name: sha(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preset', choices=('smoke', 'full'), default='full')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_OUTPUT / 'data')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    smoke = args.preset == 'smoke'
    out = (args.output or OUTPUT / f'results_{args.preset}').resolve()
    data_dir = args.data_dir.resolve()
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (data_dir, REFERENCE.resolve())):
        parser.error('Output must be separate from data and reference')
    if out.exists() and any(out.iterdir()):
        parser.error('Output must be empty')
    reference = None if smoke else read(REFERENCE / 'completed.json')
    if reference and sha(REFERENCE / 'manifest.json') != reference['manifest_sha256']:
        raise ValueError('Reference manifest checksum mismatch')
    configs = {str(s): dict(dense.config(s, smoke), public_encoder_lr=.1, rounds=2 if smoke else 250) for s in dense.SEEDS}
    manifest = dict(preset=args.preset, configs=configs, source_sha256=sha(Path(__file__)),
                    dense_source_sha256=sha(Path(dense.__file__)), reference_sha256=sha(REFERENCE / 'completed.json') if reference else None,
                    graph='full public pair affinity; symmetrized teacher distributions', evaluation='after private update, before public update')
    if reference and read(REFERENCE / 'manifest.json')['source_sha256'] != manifest['dense_source_sha256']:
        raise ValueError('Dense teacher source differs from reference')
    write(out / 'manifest.json', manifest)
    cases = [(s, p, configs[str(s)], data_dir, smoke, out, reference) for s, p in itertools.product(dense.SEEDS, dense.PARTITIONS)]
    if args.jobs == 1:
        dense.configure_threads()
        results = [run_case(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)), initializer=dense.configure_threads) as pool:
            results = list(pool.map(run_case, cases))
    rows, receipts = [], {}
    for records, hashes in results:
        rows.extend(records)
        receipts.update(hashes)
    save_csv(out / 'clusters.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=sha(out / 'manifest.json'), runs=receipts,
                                       clusters_sha256=sha(out / 'clusters.csv')))
    print(f'Finished {len(receipts)} replay trajectories in {out}', flush=True)


if __name__ == '__main__':
    main()
