"""Unit and fairness invariant tests for fair_mlp_comparison."""
import os

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.external_pilot.common import model_digest
from experiments.mnist_external_comparison.data import load_images, prepare as prepare_split
from experiments.public_scaling.certification import make_matching

from experiments.fair_mlp_comparison.local_trainer import warm_shared_models
from experiments.fair_mlp_comparison.methods import METHODS, SELF_METHOD, train_case
from experiments.fair_mlp_comparison.run import build_config


def test_identical_warm_start_and_identical_phase1_across_all_methods():
    cfg = build_config(seed=1501, rounds=2, smoke=True, ae_epochs=2)
    dataset = load_images(None, False, True)
    _, inputs, assessment, provenance = prepare_split(dict(cfg, ae_epochs=0), 'dirichlet_0.1', dataset)
    public_truth = dataset[1][provenance['ids']['public']].numpy()
    edges = make_matching(cfg['public_size'], cfg['seed'])

    initial_models, initial_decoders, top_ks, warm_digests = warm_shared_models(cfg, inputs['private'])

    round1_phase1_digests = {}
    initials = {}
    for method in METHODS:
        captured = {}

        def hook(rnd, clients, bag=captured):
            if rnd == 1:
                bag['enc'] = model_digest([c.model.encoder for c in clients])
                bag['dec'] = model_digest([c.decoder for c in clients])

        run = train_case(
            method, cfg['seed'], 'dirichlet_0.1', cfg,
            initial_models, initial_decoders, top_ks,
            inputs, assessment, edges, public_truth,
            phase1_hook=hook,
        )
        initials[method] = run['initial']
        round1_phase1_digests[method] = captured
        assert run['evaluations'][0]['round'] == 0
        assert run['evaluations'][-1]['round'] == cfg['rounds']
        if method == SELF_METHOD:
            assert run['traffic']['total_bytes'] == 0
            assert run['peak_node_cumulative_bytes'] == 0
        else:
            assert run['traffic']['total_bytes'] > 0

        for m in initial_models:
            for t in m.state_dict().values():
                assert torch.isfinite(t).all()

    ref_init = initials[SELF_METHOD]
    ref_p1 = round1_phase1_digests[SELF_METHOD]
    assert ref_init['encoder'] == warm_digests['encoder']
    assert ref_init['decoder'] == warm_digests['decoder']
    for method in METHODS:
        assert initials[method] == ref_init, f'Initial state mismatch for {method}'
        assert round1_phase1_digests[method] == ref_p1, f'Phase-1 private update mismatch for {method}'


def test_smoke_cli_output_roundtrip():
    from pathlib import Path
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / 'smoke_out'
        subprocess.run(
            [
                sys.executable, '-B', '-m', 'experiments.fair_mlp_comparison.run',
                '--synthetic', '--rounds', '2', '--jobs', '1',
                '--seeds', '1501', '--partitions', 'iid',
                '--output', str(out),
            ],
            cwd=root,
            check=True,
        )
        for name in ('aggregate_summary.csv', 'summary.csv', 'curves.csv', 'clients.csv', 'paired_vs_self.csv', 'completed.json'):
            assert (out / name).is_file(), f'Missing {name}'
