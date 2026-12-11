"""Offline unit and smoke tests for Conv2 + SimCLR/VICReg + Adaptive-K."""
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import numpy as np
import torch

from experiments.mnist_cold_start.run import config as cold_config
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.public_consensus_kmeans import adaptive_k_conv_ssl as akc
from experiments.public_consensus_kmeans import consensus_study as cs
from experiments.public_consensus_kmeans import hetero_l4_cka_control as hcka


def test_conv_encoder_tiers_and_strong_augment():
    small = akc.ConvEncoder(128)
    large = akc.ConvEncoder(256)
    x = torch.rand(8, 784)
    zs, zl = small(x), large(x)
    assert zs.shape == (8, 32)
    assert zl.shape == (8, 64)
    assert torch.allclose(zs.norm(dim=1), torch.ones(8), atol=1e-5)
    assert torch.allclose(zl.norm(dim=1), torch.ones(8), atol=1e-5)
    aug = akc.augment_digits_strong(x)
    assert aug.shape == x.shape
    assert float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0


def test_adaptive_k_conv_ssl_smoke_both_modes():
    seed = 1501
    cfg = dict(cold_config(seed, True), rounds=4)
    dataset = load_images(cs.DEFAULT_DATA, False, True)
    _, inputs, assessment, provenance = prepare(cfg, "dirichlet_0.1", dataset)
    priv_labels = [dataset[1][pids].numpy() for pids in provenance["ids"]["private"]]
    pub_truth = dataset[1][provenance["ids"]["public"]].numpy()

    res_loc = akc.train(
        inputs, assessment, cfg,
        mode="local", device="cpu", private_labels=priv_labels,
    )
    assert res_loc["traffic"]["total_bytes"] == 0
    assert res_loc["k"] is None
    assert 0.0 <= res_loc["evaluations"][-1]["repr_test"]["acc_pct"] <= 100.0

    res_fed = akc.train(
        inputs, assessment, cfg,
        mode="adaptive_k", device="cpu", select_rounds=(2, 3),
        private_labels=priv_labels, public_truth=pub_truth,
    )
    assert res_fed["initial_encoder"] == res_loc["initial_encoder"]
    assert res_fed["k_nn"] == 5 and res_fed["mut_weight"] == 0.75 and res_fed["co_weight"] == 0.25
    assert 2 <= res_fed["k"] <= 16
    assert sum(res_fed["pool_sizes"]) == len(inputs["public"])
    last = res_fed["evaluations"][-1]
    assert 0.0 <= last["repr_test"]["acc_pct"] <= 100.0
    assert np.isfinite(last["delivered_proto"]["nmi"]) and np.isfinite(last["delivered_proto"]["ari"])
    pair_events = [e for e in res_fed["network_events"] if e["kind"] == "pairs_up"]
    assert len(pair_events) == 2 * 5

    res_cka = hcka.train(
        inputs, assessment, dict(cfg, rounds=2, public_batch=16, public_steps=2),
        device="cpu", private_labels=priv_labels, do_lp=False,
    )
    assert res_cka["total_bytes"] > 0
    assert 0.0 <= res_cka["evaluations"][-1]["repr_test"]["acc_pct"] <= 100.0
