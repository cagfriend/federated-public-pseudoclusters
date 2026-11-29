"""Offline tests for stateless single-8-bit-membership protocol."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.mnist_cold_start.run import config
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.rotating_transport import Ledger
from experiments.relation_research.stateless_8bit_study import (
    derive_fixed_edge_target_uint8,
    stateless_upper_bound,
    train_stateless,
)


def test_fixed_edge_derivation_and_bounds():
    rng = np.random.default_rng(42)
    mems = [rng.integers(0, 256, (16, 10), dtype=np.uint8) for _ in range(6)]
    edges = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int64)
    u8 = derive_fixed_edge_target_uint8(mems, edges)
    assert u8.shape == (1, 3) and u8.dtype == np.uint8
    assert stateless_upper_bound(300, 10, with_pairs=False) < 100_000_000
    assert stateless_upper_bound(300, 10, with_pairs=True) < 120_000_000


def test_stateless_rotation_invariance_and_no_redundant_4bit_upload():
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cfg = dict(config(1502, True), public_encoder_lr=.1, rounds=6, max_bytes=120000000)
        models, inputs, assessment, _ = prepare(cfg, 'dirichlet_0.1', load_images('.', False, True))
        edges = make_matching(cfg['public_size'], 1502)
        for method in ('anchored_stateless', 'pairgraph_local_stateless'):
            l_fixed = Ledger(1, False)
            r_fixed = train_stateless(method, 1502, 'dirichlet_0.1', cfg, models, inputs, assessment, edges, l_fixed)
            l_rot = Ledger(1, True)
            r_rot = train_stateless(method, 1502, 'dirichlet_0.1', cfg, models, inputs, assessment, edges, l_rot)

            # Bit-for-bit identical models & metrics across all 6 coordinators
            assert r_fixed['initial'] == r_rot['initial']
            assert r_fixed['final_encoder'] == r_rot['final_encoder']
            assert [e['clients'] for e in r_fixed['evaluations']] == [e['clients'] for e in r_rot['evaluations']]
            assert [r['schedule'] for r in r_fixed['rows']] == [r['schedule'] for r in r_rot['rows']]

            # Zero fixed_up / ScoreProtocol / migration bytes; only edge_down exists
            kinds = {e['kind'] for e in l_rot.events}
            assert 'fixed_up' not in kinds and 'fixed_down' not in kinds and 'migration_up' not in kinds
            assert 'edge_down' in kinds and 'dense_up' in kinds and 'dense_down' in kinds
            assert len(l_rot.switches) == 5

            # Endpoint accounting conserved
            final_nodes = l_rot.node_rows()[-6:]
            assert sum(n['cumulative_total_bytes'] for n in final_nodes) == 2 * l_rot.snapshot()['total_bytes']
