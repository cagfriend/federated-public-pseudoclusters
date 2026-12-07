"""A: estimate the public cluster count once and distill the resulting partition."""
import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from experiments.external_pilot.common import model_digest
from experiments.external_pilot.evaluate import scores
from experiments.external_pilot.prepare import write
from experiments.mnist_external_comparison.run import save_csv
from experiments.public_consensus_kmeans import consensus_study as cs
from experiments.relation_research import dense_wire


K_MAX = 16
SCENARIOS = {
    "iid": ("iid", False),
    "dirichlet_0.1": ("dirichlet_0.1", False),
    "long_tail": ("dirichlet_0.1", True),
}


def prepare_case(dataset, cfg, scenario):
    partition, long_tail = SCENARIOS[scenario]
    models, inputs, assessment, provenance = cs.prepare(cfg, partition, dataset)
    if long_tail:
        # Use the labels only to construct a controlled public-pool imbalance.
        rng = np.random.default_rng([cfg["seed"], 9103])
        truth = dataset[1].numpy()
        available = np.setdiff1d(np.arange(len(truth)), np.concatenate(provenance["ids"]["private"]))
        sizes = [150, 100, 75, 55, 42, 32, 22, 16, 12, 8]
        public_ids = rng.permutation(np.concatenate([
            rng.choice(available[truth[available] == digit], size, replace=False)
            for digit, size in zip(rng.permutation(10), sizes)
        ]))
        inputs["public"] = dataset[0][public_ids].flatten(1).float().div_(255)
        provenance["ids"]["public"] = public_ids.tolist()
        fingerprint = hashlib.sha256()
        for tensor in (*inputs["private"], inputs["public"], assessment["test"], assessment["truth"]):
            fingerprint.update(tensor.numpy().tobytes())
        provenance["inputs_sha256"] = fingerprint.hexdigest()
    return models, inputs, assessment, provenance


def squared_distances(x, centers):
    return np.maximum((x*x).sum(1)[:, None] + (centers*centers).sum(1) - 2*x@centers.T, 0)


def fit_public_anchored(private, public, labels):
    k = int(labels.max()) + 1
    prototypes = np.stack([public[labels == i].mean(0) for i in range(k)])
    prior = 0.25 * np.bincount(labels, minlength=k)[:, None]
    centers = prototypes.copy()
    for _ in range(5):
        assigned = squared_distances(private, centers).argmin(1)
        sums = prior * prototypes
        np.add.at(sums, assigned, private)
        centers = sums / (prior + np.bincount(assigned, minlength=k)[:, None])
    nearest = np.partition(squared_distances(np.vstack([private, public]), centers), 1, axis=1)[:, :2]
    temperature = max(float(np.median(nearest[:, 1] - nearest[:, 0])) / np.log(4), 1e-8)
    return centers, temperature


def co_evidence(public, fit, queries, candidates, client, rnd, ledger):
    centers, temperature = fit
    logits = -squared_distances(public, centers) / temperature
    q = np.exp(logits - logits.max(1, keepdims=True))
    code = np.rint(255 * q / q.sum(1, keepdims=True)).astype(np.uint8)
    if client != ledger.leader:
        packet = bytes([code.shape[1]]) + dense_wire.encode_packet(code, rnd, client, 2)
        width = packet[0]
        if not 2 <= width <= K_MAX:
            raise ValueError("Invalid membership width")
        code = dense_wire.decode_packet(packet[1:], (len(public), width), rnd, client, 2)
        ledger.add(len(packet), client, ledger.leader, "membership_up")

    totals = code.sum(1, keepdims=True)
    q = code / np.maximum(1, totals)
    live = totals[:, 0] > 0
    if not live.any():
        return np.zeros(candidates.shape), np.zeros(candidates.shape, dtype=bool)
    average = q[live].mean(0)
    background = float(average @ average)
    if background >= 1 - 1e-8 or np.max(np.abs(q[live] - average)) < 1e-8:
        return np.zeros(candidates.shape), np.zeros(candidates.shape, dtype=bool)
    same = np.einsum("ik,ijk->ij", q[queries], q[candidates])
    support = live[queries, None] & live[candidates]
    return np.clip((same - background) / (1 - background), 0, 1) * support, support


def public_update(client, public, queries, candidates, teacher):
    for batch in np.array_split(np.arange(len(queries)), 4):
        with torch.no_grad():
            keys = client.model.encode(public)
        z = client.model.encode(public[queries[batch]])
        logits = torch.einsum("id,ijd->ij", z, keys[candidates[batch]]) / 0.1
        loss = F.kl_div(logits.log_softmax(1), torch.from_numpy(teacher[batch]).float(),
                        reduction="batchmean")
        client.public_opt.zero_grad()
        loss.backward()
        client.public_opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite public loss")


@torch.no_grad()
def features(client, x):
    return client.model.encode(x).double().numpy()


def train(models, inputs, assessment, cfg, evaluation_k=10):
    seed, rounds = cfg["seed"], cfg["rounds"]
    private, public = inputs["private"], inputs["public"]
    ledger = cs.Ledger(10, True)
    pairs, wire = cs.RoutedPairs(ledger), cs.ExtendedStatelessWire(ledger)
    clients = []
    for i, model in enumerate(models):
        torch.manual_seed(seed + 1520 + i)
        decoder = nn.Linear(cfg["widths"][i], public.shape[1])
        clients.append(SimpleNamespace(model=model, decoder=decoder,
            private_opt=torch.optim.Adam([*model.encoder.parameters(), *decoder.parameters()], lr=.001),
            public_opt=torch.optim.Adam(model.encoder.parameters(), lr=.001), index=i))

    evaluations = []
    evaluation_rounds = cs.evaluation_rounds(rounds)

    def evaluate(rnd):
        metrics = []
        for client, x in zip(clients, private, strict=True):
            km = KMeans(evaluation_k, n_init=3, max_iter=100, random_state=seed + 101*client.index)
            pred = km.fit(features(client, x)).predict(features(client, assessment["test"]))
            metrics.append(dict(encoder=scores(assessment["truth"].numpy(), pred, evaluation_k)))
        evaluations.append(dict(round=rnd, clients=metrics, traffic=ledger.snapshot()))

    spectra, labels_at = [], None
    fits = [None] * len(clients)
    evaluate(0)
    for rnd in range(1, rounds + 1):
        ledger.begin(rnd)
        for client, x in zip(clients, private, strict=True):
            order = cs.batches(len(x), cfg["ae_batch_size"], np.random.SeedSequence([seed, 1610, client.index, rnd]))
            for ids in order:
                hidden = F.relu(client.model.encoder.linear(x[ids]))
                loss = F.mse_loss(client.decoder(hidden).sigmoid(), x[ids])
                client.private_opt.zero_grad()
                loss.backward()
                client.private_opt.step()

        if rnd in (1, 3, 5):
            graphs = [pairs.observe(c, public, rnd, c.index != ledger.leader)[0] for c in clients]
            graph = cs.loo_mutual_knn_consensus_graph(graphs)
            eigenvalues, vectors = eigh(laplacian(graph, normed=True), subset_by_index=[0, K_MAX])
            spectra.append(np.diff(eigenvalues)[1:K_MAX])
            if rnd == 5:
                k = int(np.median(spectra, axis=0).argmax() + 2)
                embedding = vectors[:, :k]
                embedding = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-12)
                labels = KMeans(k, n_init=10, random_state=seed).fit_predict(embedding)
                labels = np.unique(labels, return_inverse=True)[1].astype(np.uint8)
                if len(np.unique(labels)) != k:
                    raise ValueError("The public partition has an empty cluster")
                packet = np.concatenate((np.array([k], dtype=np.uint8), labels))[None, :]
                labels_at = []
                for i in range(len(clients)):
                    decoded = packet[0].copy() if i == ledger.leader else wire(packet, rnd, i, 11)[0][0]
                    if not np.array_equal(decoded, packet[0]):
                        raise ValueError("Public partition differs after decoding")
                    labels_at.append(decoded[1:])

        if labels_at is not None:
            queries, candidates = cs.dense.graph(seed, rnd, len(public), 112)
            geometry, evidence = [], []
            for i, (client, x) in enumerate(zip(clients, private, strict=True)):
                z = features(client, public)
                if (rnd - 5) % 5 == 0:
                    fits[i] = fit_public_anchored(features(client, x), z, labels_at[i])
                cos = np.einsum("id,ijd->ij", z[queries], z[candidates])
                code = np.rint(127.5 * (1 + cos.clip(-1, 1))).astype(np.uint8)
                if i != ledger.leader:
                    code = wire(code, rnd, i, 1)[0]
                geometry.append(np.exp((code.astype(float) / 127.5 - 2) / .1))
                evidence.append(co_evidence(z, fits[i], queries, candidates, i, rnd, ledger))

            for i, client in enumerate(clients):
                peers = [j for j in range(len(clients)) if j != i]
                geom = np.mean([geometry[j] for j in peers], axis=0)
                mass = sum(evidence[j][0] for j in peers)
                support = sum(evidence[j][1].astype(int) for j in peers)
                teacher = geom * (1 + mass / np.maximum(1, support))
                teacher /= teacher.sum(1, keepdims=True)
                code = np.rint(255 * teacher / teacher.max(1, keepdims=True)).astype(np.uint8)
                if i != ledger.leader:
                    code = wire(code, rnd, i, 3)[0]
                public_update(client, public, queries, candidates, code / code.sum(1, keepdims=True))

        if rnd in evaluation_rounds:
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == rounds:
            print(f"seed={seed} round={rnd}/{rounds}", flush=True)

    estimated_k_ari = []
    for client, x in zip(clients, private, strict=True):
        km = KMeans(k, n_init=3, random_state=seed + client.index).fit(features(client, x))
        estimated_k_ari.append(float(adjusted_rand_score(
            assessment["truth"].numpy(), km.predict(features(client, assessment["test"])))))
    return dict(k=k, public_labels=labels.tolist(), pool_sizes=np.bincount(labels).tolist(),
                evaluations=evaluations, estimated_k_readout_ari=estimated_k_ari,
                traffic=ledger.snapshot(), node_traffic=ledger.node_rows(), network_events=ledger.events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1501, 1502])
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    args = parser.parse_args()
    if not 5 <= args.rounds <= 300 or len(set(args.seeds)) != len(args.seeds) or len(set(args.scenarios)) != len(args.scenarios):
        parser.error("Use 5–300 rounds and unique seeds and scenarios")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    cs.configure_threads()
    data = cs.load_images(args.data_dir, False, False)
    rows = []
    with threadpool_limits(1):
        for scenario in args.scenarios:
            for seed in args.seeds:
                cfg = dict(cs.cold_config(seed, False), rounds=args.rounds)
                models, inputs, assessment, provenance = prepare_case(data, cfg, scenario)
                initial = model_digest([m.encoder for m in models])
                result = train(models, inputs, assessment, cfg)
                result.update(seed=seed, scenario=scenario, initial_encoder=initial,
                              inputs_sha256=provenance["inputs_sha256"])
                write(args.output / "runs" / f"{seed}_{scenario}_A.json", result)
                final = [client["encoder"] for client in result["evaluations"][-1]["clients"]]
                rows.append(dict(scenario=scenario, seed=seed, round=args.rounds, k=result["k"],
                    acc_pct=100*np.mean([m["acc"] for m in final]), worst_acc_pct=100*min(m["acc"] for m in final),
                    nmi=np.mean([m["nmi"] for m in final]), ari=np.mean([m["ari"] for m in final]),
                    bytes=result["traffic"]["total_bytes"]))
    save_csv(args.output / "summary.csv", rows, list(rows[0]))


if __name__ == "__main__":
    main()
