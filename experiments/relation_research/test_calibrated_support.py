"""Unit tests for calibrated support-aware aggregation and wire accounting."""
import numpy as np
from experiments.mnist_cold_start.run import config
from experiments.relation_research.calibrated_support_study import (
    aggregate_calibrated,
    calibrated_wire_bound,
    raw_aggregate,
)


def sample_inputs():
    r = np.random.default_rng(17)
    cos = [r.integers(80, 250, (4, 6), dtype=np.uint8) for _ in range(6)]
    mem = [r.integers(0, 256, (12, 10), dtype=np.uint8) for _ in range(6)]
    sup = [r.integers(10, 250, 12, dtype=np.uint8) for _ in range(6)]
    q = np.arange(4)
    c = np.tile(np.arange(6, 12), (4, 1))
    return cos, mem, sup, q, c


def test_off_matches_raw_esd():
    cos, mem, sup, q, c = sample_inputs()
    for is_self in (True, False):
        a = aggregate_calibrated('off', 0, cos, mem, sup, q, c, is_self)
        b = raw_aggregate('esd_self' if is_self else 'esd_peers', 0, cos, mem, q, c)
        np.testing.assert_array_equal(a, b)


def test_zero_support_falls_back_to_geometry_cleanly():
    cos, mem, sup, q, c = sample_inputs()
    zeros = [np.zeros(12, dtype=np.uint8) for _ in range(6)]
    for mode in ('adapt_ch', 'adapt_anchor', 'cos_only'):
        for is_self in (True, False):
            a = aggregate_calibrated(mode, 0, cos, mem, zeros, q, c, is_self)
            assert np.isfinite(a).all() and (a >= 0).all()
            np.testing.assert_allclose(a.sum(axis=1), 1.0, atol=1e-12)
    # adapt_ch with zero support equals cos_only
    np.testing.assert_allclose(
        aggregate_calibrated('adapt_ch', 0, cos, mem, zeros, q, c, False),
        aggregate_calibrated('cos_only', 0, cos, mem, zeros, q, c, False),
        atol=1e-14,
    )


def test_self_is_isolated_from_peers():
    cos, mem, sup, q, c = sample_inputs()
    for mode in ('off', 'cos_only', 'adapt_ch', 'adapt_anchor'):
        a = aggregate_calibrated(mode, 0, cos, mem, sup, q, c, True)
        cos2 = [cos[0]] + [np.zeros_like(x) for x in cos[1:]]
        mem2 = [mem[0]] + [np.zeros_like(x) for x in mem[1:]]
        sup2 = [sup[0]] + [np.zeros_like(x) for x in sup[1:]]
        b = aggregate_calibrated(mode, 0, cos2, mem2, sup2, q, c, True)
        np.testing.assert_array_equal(a, b)


def test_wire_bounds():
    cfg = dict(config(1501, False), rounds=300)
    assert calibrated_wire_bound(cfg, 'off') == 94835510
    assert calibrated_wire_bound(cfg, 'knn5') == 95627510
    assert calibrated_wire_bound(cfg, 'rec') == 95627510
