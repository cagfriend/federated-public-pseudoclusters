"""Unit and invariant checks for Method 1 (public-consensus anchored cluster reset)."""
import os

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from experiments.public_consensus_kmeans import consensus_study as cs  # noqa: E402
from experiments.external_pilot.prepare import read  # noqa: E402
from experiments.mnist_cold_start.run import config as cold_config  # noqa: E402
from experiments.mnist_external_comparison.data import load_images, prepare  # noqa: E402
from experiments.mnist_trainable_relations.engine import Client  # noqa: E402
from experiments.public_scaling.certification import make_matching  # noqa: E402
from experiments.relation_research.pair_graph_teacher import PairGraphTeacher  # noqa: E402
from experiments.relation_research.rotating_transport import Ledger  # noqa: E402


def test_balanced_spectral_and_knn_bridge():
    rng = np.random.default_rng(7)
    n, k = 100, 5
    true = np.repeat(np.arange(k), n // k)
    latent = np.eye(k)[true] + 0.1 * rng.normal(size=(n, k))
    latent /= np.linalg.norm(latent, axis=1, keepdims=True)
    cos = latent @ latent.T
    np.fill_diagonal(cos, -np.inf)
    g1 = np.argsort(-cos, axis=1)[:, :8]
    g2 = np.argsort(-cos, axis=1)[:, :8]
    graph = cs.knn_consensus_graph(PairGraphTeacher(), [g1, g2])
    assert np.allclose(graph, graph.T)
    assert np.all(np.diag(graph) == 0.0)
    assert np.all(graph[np.triu_indices(n, 1)] > 0.0)
    labels = cs.balanced_spectral(graph, k, seed=1501)
    counts = np.bincount(labels, minlength=k)
    assert counts.min() == counts.max() == n // k
    assert cs.cluster_scores(true, labels, k)['acc'] >= 0.95


def test_nearest_spectral_recovers_unequal_block_sizes():
    truth = np.repeat(np.arange(3), [12, 24, 42])
    graph = np.where(truth[:, None] == truth[None, :], 1.0, 1e-4)
    np.fill_diagonal(graph, 0)
    nearest = cs.spectral_partition(graph, 3, 1501, row_norm=True, equal_capacity=False)
    equal = cs.balanced_spectral(graph, 3, 1501, row_norm=True)
    assert np.sort(np.bincount(nearest)).tolist() == [12, 24, 42]
    assert np.bincount(equal).tolist() == [26, 26, 26]


def test_anchored_em_preserves_unseen_classes_across_hetero_widths():
    cfg = dict(cold_config(1501, True), public_encoder_lr=.1)
    dataset = load_images(cs.DEFAULT_DATA, False, True)
    models, inputs, _, _ = prepare(cfg, 'dirichlet_0.1', dataset)
    # Client 0 (width=32) and Client 3 (width=64) live in different feature dimensions.
    public = inputs['public']
    rng = np.random.default_rng(42)
    y_pub = rng.integers(0, cfg['classes'], size=len(public), endpoint=False)
    for k in range(cfg['classes']):
        if (y_pub == k).sum() == 0:
            y_pub[k] = k

    for idx in (0, 3):
        c = Client(models[idx], inputs['private'][idx], cfg, idx)
        z_pub = c.model.encode(public).detach().double().numpy()
        # Private pool only occupies cluster 0's anchor neighborhood; missing classes 1..9 must stay anchored.
        priv_anchor_only = public[np.where(y_pub == 0)[0][:8]]
        centers, temp = cs.fit_consensus_anchored_clusters(
            c, priv_anchor_only, public, y_pub, anchor_weight=1.0, em_steps=5,
        )
        assert centers.shape == (cfg['classes'], models[idx].encoder.width)
        assert temp >= 1e-8 and np.isfinite(temp)
        pub_c9 = z_pub[y_pub == 9].mean(axis=0)
        # Missing cluster 9 should remain virtually identical to its public semantic centroid.
        assert np.linalg.norm(centers[9] - pub_c9) < 0.25


def test_wire_roundtrip_and_ledger_balance():
    ledger = Ledger(period=10, rotating=True)
    ledger.begin(1)
    wire = cs.ExtendedStatelessWire(ledger)
    triu = np.arange(512 * 511 // 2, dtype=np.uint8).reshape(1, -1)
    decoded_triu, _ = wire(triu, 1, 1, 12)
    assert np.array_equal(decoded_triu, triu)
    labels = (np.arange(512, dtype=np.uint8) % 10).reshape(1, -1)
    decoded_labels, _ = wire(labels, 1, 1, 11)
    assert np.array_equal(decoded_labels, labels)
    # Ledger node_rows enforces sum(tx + rx) == 2 * total_bytes internally.
    rows = ledger.node_rows()
    assert len(rows) == 12


def test_smoke_end_to_end(tmp_path):
    out = Path(tmp_path)
    if out.exists():
        import shutil
        shutil.rmtree(out)
    old_argv = sys.argv
    sys.argv = [
        'consensus_study.py',
        '--synthetic',
        '--rounds', '5',
        '--jobs', '1',
        '--seeds', '1501',
        '--partitions', 'dirichlet_0.1',
        '--methods', 'anchored_stateless,consensus_anchor_knn,consensus_anchor_cos',
        '--output', str(out),
    ]
    try:
        cs.main()
    finally:
        sys.argv = old_argv
    comp = read(out / 'completed.json')
    assert len(comp['runs']) == 3
    paired = (out / 'paired_vs_baseline.csv').read_text(encoding='utf-8')
    assert 'consensus_anchor_knn' in paired and 'consensus_anchor_cos' in paired
    summary_text = (out / 'summary.csv').read_text(encoding='utf-8')
    assert 'repr_test_acc_pct' in summary_text and 'delivered_proto_acc_pct' in summary_text
    assert 'priv_pub_acc_pct' in summary_text and 'global_private_acc_pct' in summary_text


def test_primary_v2_nearest_defaults_and_decoupled_metrics():
    seed = 1501
    partition = 'dirichlet_0.1'
    cfg = dict(cold_config(seed, True), public_encoder_lr=.1, rounds=2, max_bytes=120_000_000)
    dataset = load_images(cs.DEFAULT_DATA, False, True)
    models, inputs, assessment, provenance = prepare(cfg, partition, dataset)
    public_truth = dataset[1][provenance['ids']['public']].numpy()
    private_labels = [dataset[1][pids].numpy() for pids in provenance['ids']['private']]
    edges = make_matching(cfg['public_size'], seed)

    l_default = Ledger(10, True)
    r_default = cs.train_case(
        cs.PRIMARY_METHOD, seed, partition, cfg, models, inputs, assessment,
        edges, l_default, public_truth, anchor_weight=.25, global_period=5,
        coverage_threshold=.25, private_labels=private_labels,
    )
    l_explicit = Ledger(10, True)
    r_explicit = cs.train_case(
        cs.PRIMARY_METHOD, seed, partition, cfg, models, inputs, assessment,
        edges, l_explicit, public_truth, anchor_weight=.25, global_period=5,
        coverage_threshold=.25, public_distill_lr=1e-4, public_ae_anchor=True,
        private_labels=private_labels,
    )
    assert r_default['final_encoder'] == r_explicit['final_encoder']
    assert r_default['traffic'] == r_explicit['traffic']
    last_dec = r_default['evaluations'][-1]['decoupled']
    for key in ('repr_test', 'priv_pub_kmeans', 'delivered_proto', 'global_private_consensus'):
        assert key in last_dec
        assert 0.0 <= last_dec[key]['acc_pct'] <= 100.0
    # Zero extra communication from public_ae_anchor: uplink still has no consensus_up.
    assert 'consensus_up' not in {e['kind'] for e in l_default.events}


def test_coverage_distance_preserves_cluster_permutations():
    public = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
    labels = np.array([0, 0, 1, 1])
    assert cs.coverage_distance(public, public, labels, 2) == 0.0
    assert cs.coverage_distance(public[:2], public, labels, 2) == 0.5
    assert cs.coverage_distance(public[:2], public, 1 - labels, 2) == 0.5


def test_knn_300_round_communication_bound():
    assert cs.stateless_baseline_upper_bound(300, 10) == 108_077_696
    assert cs.knn_consensus_upper_bound(300, 10, 5, 512) == 108_236_096


def test_adaptive_all_consensus_matches_fixed_knn():
    seed = 1501
    partition = 'dirichlet_0.1'
    cfg = dict(cold_config(seed, True), public_encoder_lr=.1, rounds=2, max_bytes=120_000_000)
    dataset = load_images(cs.DEFAULT_DATA, False, True)
    models, inputs, assessment, provenance = prepare(cfg, partition, dataset)
    truth = dataset[1][provenance['ids']['public']].numpy()
    edges = make_matching(cfg['public_size'], seed)
    fixed = cs.train_case('consensus_anchor_knn', seed, partition, cfg, models, inputs,
                          assessment, edges, Ledger(10, True), truth, anchor_weight=.25)
    adaptive = cs.train_case(cs.ADAPTIVE_METHOD, seed, partition, cfg, models, inputs,
                             assessment, edges, Ledger(10, True), truth, anchor_weight=.25,
                             coverage_threshold=0.0)
    assert fixed['final_encoder'] == adaptive['final_encoder']
    assert fixed['traffic'] == adaptive['traffic']
    assert len(adaptive['center_choices']) == len(models)
    assert all(row['center_source'] == 'consensus' for row in adaptive['center_choices'])


def test_loo_mutual_knn_and_njw_spectral_poisoned_client():
    rng = np.random.default_rng(7)
    n, k = 100, 5
    true = np.repeat(np.arange(k), n // k)
    latent = np.eye(k)[true] + 0.1 * rng.normal(size=(n, k))
    latent /= np.linalg.norm(latent, axis=1, keepdims=True)
    cos = latent @ latent.T
    np.fill_diagonal(cos, -np.inf)
    clean_g = np.argsort(-cos, axis=1)[:, :8]
    poisoned = rng.integers(0, n, size=(n, 8))

    graph = cs.loo_mutual_knn_consensus_graph([clean_g, clean_g, clean_g, poisoned])
    assert np.allclose(graph, graph.T)
    assert np.all(np.diag(graph) == 0.0)
    assert np.all(graph[np.triu_indices(n, 1)] > 0.0)

    labels = cs.balanced_spectral(graph, k, seed=1501, row_norm=True)
    counts = np.bincount(labels, minlength=k)
    assert counts.min() == counts.max() == n // k
    assert cs.cluster_scores(true, labels, k)['acc'] >= 0.95


def test_adaptive_v2_rotation_invariance_and_zero_uplink():
    seed = 1502
    partition = 'dirichlet_0.1'
    cfg = dict(cold_config(seed, True), public_encoder_lr=.1, rounds=6, max_bytes=120_000_000)
    dataset = load_images(cs.DEFAULT_DATA, False, True)
    models, inputs, assessment, provenance = prepare(cfg, partition, dataset)
    truth = dataset[1][provenance['ids']['public']].numpy()
    edges = make_matching(cfg['public_size'], seed)

    l_fixed = Ledger(1, False)
    r_fixed = cs.train_case(
        cs.ADAPTIVE_V2_METHOD, seed, partition, cfg, models, inputs, assessment,
        edges, l_fixed, truth, anchor_weight=.25, global_period=5, coverage_threshold=.25,
    )
    l_rot = Ledger(1, True)
    r_rot = cs.train_case(
        cs.ADAPTIVE_V2_METHOD, seed, partition, cfg, models, inputs, assessment,
        edges, l_rot, truth, anchor_weight=.25, global_period=5, coverage_threshold=.25,
    )
    assert r_fixed['initial'] == r_rot['initial']
    assert r_fixed['final_encoder'] == r_rot['final_encoder']
    assert [e['clients'] for e in r_fixed['evaluations']] == [e['clients'] for e in r_rot['evaluations']]
    assert [r['schedule'] for r in r_fixed['rows']] == [r['schedule'] for r in r_rot['rows']]

    kinds = {e['kind'] for e in l_rot.events}
    assert 'fixed_up' not in kinds and 'fixed_down' not in kinds
    assert 'migration_up' not in kinds and 'consensus_up' not in kinds
    assert 'consensus_down' in kinds
    assert len(l_rot.switches) == 5
    final_nodes = l_rot.node_rows()[-6:]
    assert sum(n['cumulative_total_bytes'] for n in final_nodes) == 2 * l_rot.snapshot()['total_bytes']


if __name__ == '__main__':
    test_balanced_spectral_and_knn_bridge()
    test_anchored_em_preserves_unseen_classes_across_hetero_widths()
    test_wire_roundtrip_and_ledger_balance()
    with TemporaryDirectory() as directory:
        test_smoke_end_to_end(Path(directory) / 'smoke')
    test_coverage_distance_preserves_cluster_permutations()
    test_knn_300_round_communication_bound()
    test_adaptive_all_consensus_matches_fixed_knn()
    test_loo_mutual_knn_and_njw_spectral_poisoned_client()
    test_adaptive_v2_rotation_invariance_and_zero_uplink()
    test_primary_v2_nearest_defaults_and_decoupled_metrics()
    print('All unit and smoke checks passed.', flush=True)
