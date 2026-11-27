"""Compare three heads on a shared dense-teacher encoder trajectory."""

import argparse
import copy
import itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.manifold import spectral_embedding
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_public_cluster_audit.run import affinity
from experiments.mnist_trainable_relations.engine import Client, fit_clusters
from experiments.external_pilot.common import batches
from experiments.external_pilot.evaluate import scores
from experiments.public_scaling.certification import make_matching

OUTPUT = ROOT / 'outputs/mnist_pseudocluster_heads'
PERIOD = 10
HEAD_WEIGHT = 1.0


def balanced_partition(features, classes, seed):
    # Uniform prior only on the public pool; never balance non-IID private data.
    centers = KMeans(n_clusters=classes,n_init=10,max_iter=100,random_state=seed).fit(features).cluster_centers_
    counts = np.full(classes,len(features)//classes,dtype=int)
    counts[:len(features)%classes] += 1
    slots = np.repeat(np.arange(classes),counts)
    labels = None
    for _ in range(5):
        distance = (features**2).sum(axis=1,keepdims=True)+(centers**2).sum(axis=1)-2*features@centers.T
        rows,columns = linear_sum_assignment(distance[:,slots])
        updated = np.empty(len(features),dtype=np.uint8)
        updated[rows] = slots[columns]
        if labels is not None and np.array_equal(updated,labels):
            break
        labels = updated
        centers = np.stack([features[labels==k].mean(axis=0) for k in range(classes)])
    return labels


def balanced_spectral(graph,classes,seed):
    embedding = spectral_embedding(graph,n_components=classes,random_state=seed,drop_first=False,eigen_solver='arpack')
    return balanced_partition(embedding,classes,seed)


def neighbor_predict(public_features,test_features,labels,neighbors=8):
    cosine = test_features@public_features.T
    indices = np.argpartition(cosine,-neighbors,axis=1)[:,-neighbors:]
    scores = np.take_along_axis(cosine,indices,axis=1)
    weights = np.exp((scores-scores.max(axis=1,keepdims=True))/.05)
    classes = np.unique(labels)
    votes = np.stack([(weights*(labels[indices]==k)).sum(axis=1) for k in classes],axis=1)
    return classes[votes.argmax(axis=1)]


def kernel_predict_all(public_features,test_features,label_sources):
    distance=(public_features**2).sum(axis=1)[:,None]+(public_features**2).sum(axis=1)[None,:]-2*public_features@public_features.T
    bandwidth=max(float(np.median(distance[np.triu_indices(len(public_features),1)])),1e-8)
    kernel=np.exp(-distance.clip(0)/bandwidth)
    query=(test_features**2).sum(axis=1)[:,None]+(public_features**2).sum(axis=1)[None,:]-2*test_features@public_features.T
    cross=np.exp(-query.clip(0)/bandwidth)
    names=list(label_sources)
    targets=np.concatenate([np.eye(10)[label_sources[name]] for name in names],axis=1)
    coefficients=np.linalg.solve(kernel+.1*np.eye(len(kernel)),targets)
    predictions=cross@coefficients
    return {name:predictions[:,10*i:10*(i+1)].argmax(axis=1) for i,name in enumerate(names)}


def prototype_predict(public_features, test_features, assignments, spherical=False):
    classes = np.unique(assignments)
    centers = np.stack([public_features[assignments == k].mean(axis=0) for k in classes])
    if spherical:
        centers = centers / np.linalg.norm(centers, axis=1, keepdims=True).clip(1e-12)
        winner = (test_features @ centers.T).argmax(axis=1)
    else:
        distances = (test_features**2).sum(axis=1, keepdims=True) + (centers**2).sum(axis=1) - 2 * test_features @ centers.T
        winner = distances.argmin(axis=1)
    return classes[winner]


def run_case(args):
    seed, partition, cfg, data_dir, smoke, output, manifest_hash = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, smoke)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        clients = []
        pseudo = None
        refined = None
        geometry_matrices = []
        extra_up = extra_down = 0
        call_count = 0
        matrices = []
        original_client, original_encode = dense.Client, dense.encode_teacher

        class ThreeHeads(Client):
            def __init__(self, model, private, config, index):
                super().__init__(model, private, config, index)
                self.extra = [copy.deepcopy(self.head), copy.deepcopy(self.head)]
                self.extra_optimizers = [torch.optim.SGD(h.parameters(), lr=config['head_lr']) for h in self.extra]
                self.public_optimizers = [torch.optim.SGD(h.parameters(), lr=config['head_lr'] * config['public_weights'][index]) for h in self.extra]
                clients.append(self)

            def update_private(self, private, order):
                private_order = list(order)
                result = super().update_private(private, private_order)
                # Reconstruct the same per-batch private head updates using the
                # encoder state at each original private step via the hook below.
                return result

            def evaluate(self, private, evaluation):
                result = super().evaluate(private, evaluation)
                with torch.no_grad():
                    features = self.model.encode(evaluation['test'])
                    for name, head in zip(('self_public', 'peer_public'), self.extra, strict=True):
                        labels = head(features).argmax(dim=1).numpy()
                        result[name] = scores(evaluation['truth'].numpy(), labels, self.cfg['classes'])
                    public_features = self.model.encode(inputs['public']).double().numpy()
                    test_features = features.double().numpy()
                    local_labels = fit_clusters(public_features, self.cfg, self.index).labels_
                    label_sources = {'public_kmeans': local_labels}
                    if pseudo is not None:
                        label_sources['self_proto'] = pseudo[self.index][0]
                        label_sources['peer_proto'] = pseudo[self.index][1]
                        label_sources['shuffle_proto'] = np.random.default_rng(np.random.SeedSequence([seed, 9721, self.index])).permutation(pseudo[self.index][1])
                    else:
                        label_sources.update(self_proto=local_labels, peer_proto=local_labels, shuffle_proto=local_labels)
                    label_sources['balanced_kmeans'] = balanced_partition(public_features, self.cfg['classes'], seed+self.index)
                    if refined is not None:
                        label_sources.update(balanced_self=refined[self.index][0], balanced_peer=refined[self.index][1], balanced_mix=refined[self.index][2])
                    else:
                        label_sources.update(balanced_self=local_labels, balanced_peer=local_labels, balanced_mix=local_labels)
                    result['prototype_available'] = pseudo is not None
                    kernel_predictions = kernel_predict_all(public_features,test_features,label_sources)
                    for label_name, assignments in label_sources.items():
                        for spherical in (False, True):
                            prediction = prototype_predict(public_features, test_features, assignments, spherical)
                            suffix = '_cos' if spherical else '_euclid'
                            result[label_name + suffix] = scores(evaluation['truth'].numpy(), prediction, self.cfg['classes'])
                        prediction = neighbor_predict(public_features, test_features, assignments, neighbors=8)
                        result[label_name + '_knn'] = scores(evaluation['truth'].numpy(), prediction, self.cfg['classes'])
                        result[label_name + '_rbf'] = scores(evaluation['truth'].numpy(), kernel_predictions[label_name], self.cfg['classes'])
                return result

        # Each extra head sees the exact private features used by the original
        # head, including the encoder state before that batch's optimizer step.
        original_step = torch.optim.SGD.step
        def patched_step(optimizer, *a, **kw):
            for c in clients:
                if optimizer is c.head_optimizer:
                    features, labels = c._private_batch
                    for head, opt in zip(c.extra, c.extra_optimizers, strict=True):
                        opt.zero_grad(set_to_none=True)
                        F.cross_entropy(head(features), labels).backward()
                        original_step(opt)
            return original_step(optimizer, *a, **kw)

        original_update = ThreeHeads.update_private
        def update_private(c, private, order):
            # Hook the head forward to capture detached features and match the
            # corresponding labels without altering the encoder.
            iterator = iter(list(order))
            def capture(_module, arguments):
                ids = next(iterator)
                c._private_batch = (arguments[0].detach(), c.pseudo[ids])
            handle = c.head.register_forward_pre_hook(capture)
            try:
                return original_update(c, private, batches(len(private), cfg['ae_batch_size'],
                                       np.random.SeedSequence([seed, 1610, c.index, current_round[0]])))
            finally:
                handle.remove()

        ThreeHeads.update_private = update_private
        current_round = [0]

        def teacher_hook(client, public, fit, queries, candidates):
            nonlocal call_count, pseudo, refined, extra_up, extra_down
            answer = original_encode(client, public, fit, queries, candidates)
            call_count += 1
            rnd = (call_count - 1) // len(cfg['widths']) + 1
            if (rnd - 1) % PERIOD == 0:
                n = len(public)
                indices = np.arange(n)
                cosine, membership = original_encode(client, public, fit, indices, np.broadcast_to(indices, (n, n)))
                if client.index:
                    triangular, size = dense.serialize_array(cosine[np.triu_indices(n, 1)], rnd, client.index, 4)
                    extra_up += size
                    cosine = cosine.copy()
                    cosine[np.triu_indices(n, 1)] = triangular
                    cosine[(np.triu_indices(n, 1)[1], np.triu_indices(n, 1)[0])] = triangular
                matrices.append(affinity(cosine, membership))
                logits = cosine.astype(np.float64) / 127.5 - 1
                np.fill_diagonal(logits, -1e9)
                geometry = dense.distribution(logits / dense.TEMPERATURE)
                geometry_matrices.append((geometry + geometry.T) / 2)
                if len(matrices) == len(clients):
                    pseudo = []
                    for i in range(len(clients)):
                        other = np.mean([m for j, m in enumerate(matrices) if i != j], axis=0)
                        pair = []
                        for matrix in (matrices[i], other):
                            labels = SpectralClustering(n_clusters=cfg['classes'], affinity='precomputed',
                                assign_labels='kmeans', n_init=10, random_state=seed+i).fit_predict(matrix).astype(np.uint8)
                            pair.append(labels)
                        if i:
                            pair[1], size = dense.serialize_array(pair[1], rnd, i, 5)
                            extra_down += size
                        pseudo.append(pair)
                    refined = []
                    for i in range(len(clients)):
                        peer_geometry = np.mean([g for j,g in enumerate(geometry_matrices) if i != j], axis=0)
                        graph_sources = (geometry_matrices[i],peer_geometry,.5*geometry_matrices[i]+.5*peer_geometry)
                        labels_for_client = [balanced_spectral(g,cfg['classes'],seed+i) for g in graph_sources]
                        if i:
                            for k in (1,2):
                                labels_for_client[k], size = dense.serialize_array(labels_for_client[k],rnd,i,6+k)
                                extra_down += size
                        refined.append(labels_for_client)
                    geometry_matrices.clear()
                    matrices.clear()
            if client.index == len(clients)-1:
                n = len(public)
                rng = np.random.default_rng(np.random.SeedSequence([seed, 4824, rnd]))
                sample = rng.choice(n * (n - 1) // 2, size=min(2048, n * (n - 1) // 2), replace=False)
                left, right = np.triu_indices(n, 1)
                left, right = left[sample], right[sample]
                for c in clients:
                    with torch.no_grad():
                        z = c.model.encode(public).detach()
                    for k, (head, opt) in enumerate(zip(c.extra, c.public_optimizers, strict=True)):
                        target = torch.tensor(pseudo[c.index][k][left] == pseudo[c.index][k][right])
                        if not target.any() or target.all():
                            raise ValueError('Pseudo-cluster sample lacks positive or negative pairs')
                        opt.zero_grad(set_to_none=True)
                        probabilities = head(z).softmax(dim=1)
                        agreement = (probabilities[left] * probabilities[right]).sum(dim=1).clamp(1e-7, 1-1e-7)
                        loss = .5 * (-agreement[target].log().mean() - (1-agreement[~target]).log().mean())
                        (HEAD_WEIGHT * loss).backward()
                        opt.step()
            return answer

        # Track the round at the start of each set of private updates.
        def round_update(c, private, order):
            if c.index == 0:
                current_round[0] += 1
            return update_private(c, private, order)

        ThreeHeads.update_private = round_update
        dense.Client, dense.encode_teacher = ThreeHeads, teacher_hook
        torch.optim.SGD.step = patched_step
        try:
            run = dense.train(dict(seed=seed, partition=partition, scope='peers'), cfg, models, inputs,
                              assessment, make_matching(cfg['public_size'], seed))
        finally:
            dense.Client, dense.encode_teacher = original_client, original_encode
            torch.optim.SGD.step = original_step
        run.update(provenance=provenance, manifest_sha256=manifest_hash,
                   extra_up=extra_up, extra_down=extra_down,
                   total_bytes=run['traffic']['total_bytes'] + extra_up + extra_down)
        if not smoke and run['total_bytes'] >= 120_000_000:
            raise ValueError('Communication budget exceeded')
        cache = {'truth':assessment['truth'].numpy()}
        for c in clients:
            with torch.no_grad():
                pub = c.model.encode(inputs['public']).double().numpy()
                test = c.model.encode(assessment['test']).double().numpy()
            cache[f'public_{c.index}'],cache[f'test_{c.index}'] = pub,test
            cache[f'local_labels_{c.index}'] = fit_clusters(pub,cfg,c.index).labels_
            cache[f'balanced_local_{c.index}'] = balanced_partition(pub,cfg['classes'],seed+c.index)
            for name, labels in zip(('self','peer'),pseudo[c.index],strict=True):
                cache[f'{name}_labels_{c.index}'] = labels
            for name, labels in zip(('balanced_self','balanced_peer','balanced_mix'),refined[c.index],strict=True):
                cache[f'{name}_labels_{c.index}'] = labels
        feature_path = output / 'runs' / f'features_{seed}_{partition}.npz'
        feature_path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(feature_path,**cache)
        run['feature_cache_sha256'] = sha(feature_path)
        path = output / 'runs' / f'{seed}_{partition}.json'
        write(path, run)
        rows = []
        for point in run['evaluations']:
            row = dict(seed=seed, partition=partition, round=point['round'],
                       prototype_available=all(c['prototype_available'] for c in point['clients']),
                       total_bytes=run['total_bytes'])
            for name, key in [('native','native'), ('self','self_public'), ('peers','peer_public')] + [(n+s,n+s) for n in ('public_kmeans','self_proto','peer_proto','shuffle_proto','balanced_kmeans','balanced_self','balanced_peer','balanced_mix') for s in ('_cos','_euclid','_knn','_rbf')]:
                for metric in ('acc', 'nmi', 'ari', 'largest'):
                    row[f'{name}_{metric}'] = float(np.mean([c[key][metric] for c in point['clients']]))
                row[f'{name}_worst_acc'] = min(c[key]['acc'] for c in point['clients'])
            rows.append(row)
        return rows, {path.name: sha(path), feature_path.name:sha(feature_path)}


def main():
    parser = argparse.ArgumentParser(description='Cross-client spectral prototype readout on an unchanged encoder trajectory')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='iid,dirichlet_0.1')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.jobs < 1:
        parser.error('Research entry is short-only, 1..100 rounds')
    out, data_dir = args.output.resolve(), args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out) or (out.exists() and any(out.iterdir())):
        parser.error('Use a new empty output separate from data')
    seeds = [int(s) for s in args.seeds.split(',')]
    parts = args.partitions.split(',')
    if any(p not in ('iid','dirichlet_0.1') for p in parts):
        parser.error('Unknown partition')
    configs = {str(s): dict(dense.config(s, False), public_encoder_lr=.1, rounds=args.rounds) for s in seeds}
    manifest = dict(options=vars(args) | dict(output=str(out),data_dir=str(data_dir)),configs=configs,
                    source_sha256=sha(Path(__file__)),dense_source_sha256=sha(Path(dense.__file__)),
                    original_heads_sha256=sha(ROOT/'experiments/mnist_pseudocluster_heads/run.py'),
                    full_300_wire_upper_bound=114_697_910,
                    note='Frozen candidate: .5 self geometry + .5 peer geometry, balanced spectral public labels, local RBF ridge alpha=.1 and median pair-distance bandwidth. Original encoder and heads intact. Two extra label packets accounted. Truth only scoring. Other readouts are controls.')
    write(out/'manifest.json',manifest)
    cases=[(s,p,configs[str(s)],data_dir,False,out,sha(out/'manifest.json')) for s,p in itertools.product(seeds,parts)]
    if args.jobs==1:
        dense.configure_threads();results=[run_case(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs,len(cases)),initializer=dense.configure_threads) as pool:
            results=list(pool.map(run_case,cases))
    rows,hashes=[],{}
    for rr,hh in results:
        rows.extend(rr);hashes.update(hh)
    save_csv(out/'heads.csv',rows,list(rows[0]))
    write(out/'completed.json',dict(manifest_sha256=sha(out/'manifest.json'),runs=hashes,report_sha256=sha(out/'heads.csv')))
    print('Completed prototype short research:',out,flush=True)


if __name__=='__main__':
    main()