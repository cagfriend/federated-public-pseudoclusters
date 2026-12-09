"""Offline unit and smoke tests for the primary adaptive-K method (unknown_k_baseline.py)."""
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
import numpy as np

from experiments.mnist_cold_start.run import config as cold_config
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.public_consensus_kmeans import consensus_study as cs
from experiments.public_consensus_kmeans import unknown_k_baseline as uk


def test_select_k_peak_prefers_largest_candidate_above_threshold():
    # index 0 -> k=2, index 2 -> k=4 (max=1.0), index 8 -> k=10 (0.75 >= 0.7)
    s1 = np.zeros(uk.K_MAX - uk.K_MIN + 1)
    s1[2] = 1.0
    s1[8] = 0.75
    s1[12] = 0.4
    assert uk.select_k_peak([s1, s1, s1], peak_alpha=0.7) == 10
    assert uk.select_k_peak([s1, s1, s1], peak_alpha=1.0) == 4


def test_adaptive_k_warmup_select_and_decoupled_eval_smoke():
    seed = 1501
    cfg = dict(cold_config(seed, True), rounds=5)
    dataset = load_images(cs.DEFAULT_DATA, False, True)
    models, inputs, assessment, provenance = prepare(cfg, "dirichlet_0.1", dataset)
    private_labels = [dataset[1][pids].numpy() for pids in provenance["ids"]["private"]]

    result = uk.train(
        models, inputs, assessment, cfg,
        select_rounds=(2, 3, 4),
        peak_alpha=0.7,
        public_distill_lr=1e-4,
        public_ae_anchor=True,
        private_labels=private_labels,
    )
    assert uk.K_MIN <= result["k"] <= uk.K_MAX
    assert sum(result["pool_sizes"]) == len(inputs["public"])
    last_dec = result["evaluations"][-1]["decoupled"]
    assert 0.0 <= last_dec["repr_test"]["acc_pct"] <= 100.0
    assert 0.0 <= last_dec["priv_pub_kmeans"]["acc_pct"] <= 100.0
    assert "delivered_proto" in last_dec and np.isfinite(last_dec["delivered_proto"]["nmi"])
    assert "global_private_fits" in last_dec and np.isfinite(last_dec["global_private_fits"]["ari"])
    # Neighbor graphs uploaded only during the 3 select_rounds.
    pair_events = [e for e in result["network_events"] if e["kind"] == "pairs_up"]
    assert len(pair_events) == 3 * 5
