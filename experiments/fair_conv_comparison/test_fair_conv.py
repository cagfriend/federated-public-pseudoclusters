"""Unit, architectural invariant, and fairness tests for fair_conv_comparison."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

os.environ.setdefault('LOKY_MAX_CPU_COUNT', '1')

import torch

from experiments.external_pilot.common import model_digest
from experiments.fair_conv_comparison.local_trainer import warm_shared_conv_models
from experiments.fair_conv_comparison.methods import METHODS, SELF_METHOD, train_case
from experiments.fair_conv_comparison.models import BilinearConvDecoder, CONV_ARCHS, FairConvModel
from experiments.fair_conv_comparison.run import build_config
from experiments.fair_mlp_comparison import methods as mlp_methods
from experiments.mnist_external_comparison.data import load_images, prepare as prepare_split
from experiments.public_scaling.certification import make_matching


def test_conv_arch_variants_and_groupnorm_have_no_running_stats():
    x = torch.rand(4, 784)
    for arch in CONV_ARCHS:
        for width in (32, 64, 128, 256):
            model = FairConvModel(width, arch=arch)
            dec = BilinearConvDecoder(
                model.encoder.width,
                model.encoder.c1,
                model.encoder.c2,
                norm_mode=model.encoder.norm_mode,
                spatial=model.encoder.spatial,
            )
            raw = model.encoder.encode_raw(x)
            z = model.encode(x)
            proj = model(x)
            rec = dec(raw)
            assert raw.shape == (4, model.encoder.width)
            assert z.shape == (4, model.encoder.width)
            assert proj.shape == (4, 32)
            assert rec.shape == (4, 784)
            assert torch.allclose(torch.linalg.vector_norm(z, dim=1), torch.ones(4), atol=1e-5)
            # GroupNorm must stay buffer-free so momentum encoder EMA stays exact.
            assert dict(model.encoder.named_buffers()) == {}
        small = FairConvModel(128, arch=arch)
        large = FairConvModel(256, arch=arch)
        assert large.encoder.width > small.encoder.width


def test_identical_warm_start_and_identical_phase1_across_all_methods():
    orig_global_cls = mlp_methods.FairMLPModel
    cfg = build_config(seed=1501, rounds=2, smoke=True, ae_epochs=2)
    dataset = load_images(None, False, True)
    _, inputs, assessment, provenance = prepare_split(dict(cfg, ae_epochs=0), 'dirichlet_0.1', dataset)
    public_truth = dataset[1][provenance['ids']['public']].numpy()
    edges = make_matching(cfg['public_size'], cfg['seed'])

    initial_models, initial_decoders, top_ks, warm_digests = warm_shared_conv_models(
        cfg, inputs['private'], arch=cfg['arch'],
    )

    round1_phase1_digests = {}
    initials = {}
    for method in METHODS:
        captured = {}

        def hook(rnd, clients, bag=captured):
            if rnd == 1:
                bag['enc'] = model_digest([c.model.encoder for c in clients])
                bag['dec'] = model_digest([c.decoder for c in clients])

        run = train_case(
            method,
            cfg['seed'],
            'dirichlet_0.1',
            cfg,
            initial_models,
            initial_decoders,
            top_ks,
            inputs,
            assessment,
            edges,
            public_truth,
            arch=cfg['arch'],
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

    assert mlp_methods.FairMLPModel is orig_global_cls
    ref_init = initials[SELF_METHOD]
    ref_p1 = round1_phase1_digests[SELF_METHOD]
    assert ref_init['encoder'] == warm_digests['encoder']
    assert ref_init['decoder'] == warm_digests['decoder']
    for method in METHODS:
        assert initials[method] == ref_init, f'Initial state mismatch for {method}'
        assert round1_phase1_digests[method] == ref_p1, f'Phase-1 private update mismatch for {method}'


def test_smoke_cli_output_roundtrip():
    root = Path(__file__).resolve().parents[2]
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / 'smoke_conv_out'
        subprocess.run(
            [
                sys.executable,
                '-B',
                '-m',
                'experiments.fair_conv_comparison.run',
                '--synthetic',
                '--rounds',
                '2',
                '--jobs',
                '1',
                '--seeds',
                '1501',
                '--partitions',
                'iid',
                '--output',
                str(out),
            ],
            cwd=root,
            check=True,
        )
        for name in (
            'aggregate_summary.csv',
            'summary.csv',
            'curves.csv',
            'clients.csv',
            'paired_vs_self.csv',
            'completed.json',
            'manifest.json',
        ):
            assert (out / name).is_file(), f'Missing {name}'
