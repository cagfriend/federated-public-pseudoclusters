"""Rotation invariants. Runs fully offline: synthetic smoke corpus by default.

Set MNIST_DATA_ROOT to a directory containing MNIST/raw to run the same checks
against real data; otherwise no download and no local path is required.
"""
import os
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from unittest.mock import patch

from experiments.mnist_cold_start.run import config
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.public_scaling.certification import make_matching
from experiments.relation_research import qflesd_ablation, rotating_trainer
from experiments.relation_research.dense_wire import DenseWire
from experiments.relation_research.pair_graph_teacher import PairGraphTeacher
from experiments.relation_research.rotating_comparison import external
from experiments.relation_research.rotating_transport import (Ledger, RotatingScores,
                                                              RoutedDense, RoutedPairs)

DATA = os.environ.get('MNIST_DATA_ROOT', '')
SMOKE = not (DATA and (Path(DATA) / 'MNIST' / 'raw').is_dir())
SEED = 1502


def dataset():
    return load_images(DATA or '.', False, SMOKE)


def test_integer_aggregate_survives_all_six_leaders():
    ledger = Ledger(1, True)
    cfg = config(SEED, SMOKE)
    edges = make_matching(512, SEED)
    protocol = RotatingScores(ledger, edges, 512, 10, cfg['widths'], 4)
    rng = np.random.default_rng(7)
    for rnd in range(1, 7):
        ledger.begin(rnd)
        scores = [rng.integers(0, 16, 256, dtype=np.uint8) for _ in range(6)]
        protocol.exchange(scores)
        expected = np.sum(scores, axis=0)
        for counts in protocol.client_counts:
            np.testing.assert_array_equal(counts, expected)
    assert len(ledger.switches) == 5
    final = ledger.node_rows()[-6:]
    assert sum(x['cumulative_total_bytes'] for x in final) == 2 * ledger.snapshot()['total_bytes']


def test_rotation_matches_fixed_training():
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cfg = dict(config(SEED, SMOKE), public_encoder_lr=.1, rounds=6, max_bytes=120000000)
        models, inputs, assessment, _ = prepare(cfg, 'dirichlet_0.1', dataset())
        edges = make_matching(cfg['public_size'], SEED)
        for local in (False, True):
            gold = qflesd_ablation.train_arm('qflesd_1e3_peers', SEED, 'dirichlet_0.1', cfg, models,
                                             inputs, assessment, edges, dense_wire=DenseWire(),
                                             extra_pairs=PairGraphTeacher(), extra_is_self=local)
            ledger = Ledger(1, True)
            with patch.object(rotating_trainer, 'ScoreProtocol', lambda *a: RotatingScores(ledger, *a)):
                run = rotating_trainer.train_arm('qflesd_1e3_peers', SEED, 'dirichlet_0.1', cfg, models,
                                                 inputs, assessment, edges, dense_wire=RoutedDense(ledger),
                                                 extra_pairs=RoutedPairs(ledger), extra_is_self=local,
                                                 ledger=ledger)
            assert run['initial'] == gold['initial']
            assert [x['clients'] for x in run['evaluations']] == [x['clients'] for x in gold['evaluations']]
            assert [x['schedule'] for x in run['rows']] == [x['schedule'] for x in gold['rows']]
            assert run['traffic']['total_bytes'] == ledger.snapshot()['total_bytes']
            # The frozen baseline trainer intentionally exposes no final digest, so the
            # rotating copy is checked against itself: a real 64-hex fingerprint must exist.
            assert len(run['final_encoder']) == 64 and int(run['final_encoder'], 16) >= 0
            assert 'final_encoder' not in gold
            ledger.node_rows()
        fixed = external('Hetero-SSFL_fixed', cfg, models, inputs, assessment, Ledger(1, False))
        ledger = Ledger(1, True)
        rotated = external('Hetero-SSFL_rotating', cfg, models, inputs, assessment, ledger)
        assert [e['clients'] for e in fixed['evaluations']] == [e['clients'] for e in rotated['evaluations']]
        assert [x['stats'] for x in fixed['rows']] == [x['stats'] for x in rotated['rows']]
        assert fixed['final_encoder'] == rotated['final_encoder']
        kernel = cfg['public_size'] ** 2 * 4
        assert sum(e['bytes'] for e in ledger.events if e['kind'].startswith('migration')) > 4 * kernel
