"""CPU-only actual-source aggregation tests: no training imports or datasets."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import unittest

HERE = Path(__file__).resolve().parent


def load(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace, tree


DENSE, _ = load(HERE.parent / "mnist_dense_teacher" / "run.py", {"distribution"}, {"np": np})
BASE, BASE_TREE = load(HERE / "poe_distill.py", {"client_reliability", "aggregate_teacher"},
                       {"np": np, "dense": SimpleNamespace(**DENSE)})
BASE["TEMPERATURE"] = next(ast.literal_eval(n.value) for n in BASE_TREE.body
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TEMPERATURE" for t in n.targets))
STUDY, STUDY_TREE = load(HERE / "normalization_study.py", {"aggregate_with_details"},
    {"np": np, "base": SimpleNamespace(**BASE), "_RAW": BASE["aggregate_teacher"]})
STUDY["SETTINGS"] = next(ast.literal_eval(n.value) for n in STUDY_TREE.body
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SETTINGS" for t in n.targets))
AGG = STUDY["aggregate_with_details"]


def wire():
    rng = np.random.default_rng(61923)
    cos = [rng.integers(25, 225, (5, 4), dtype=np.uint8) for _ in range(6)]
    mem = [rng.integers(0, 256, (12, 3), dtype=np.uint8) for _ in range(6)]
    for m in mem:
        m[0] = 0
    return cos, mem, np.arange(5), np.tile(np.arange(8, 12), (5, 1))


def _check_baseline_exact_equivalence(wire, arm, idx):
    expected = BASE["aggregate_teacher"](arm, idx, *wire)
    spy = Mock(wraps=BASE["aggregate_teacher"])
    previous = STUDY["_RAW"]
    try:
        STUDY["_RAW"] = spy
        actual, _ = AGG(arm, idx, *wire, details=True)
        spy.assert_called_once_with(arm, idx, *wire)
        np.testing.assert_array_equal(actual, expected)
    finally:
        STUDY["_RAW"] = previous


def _check_normexp_equivalence(wire, arm, idx):
    actual, _ = AGG(arm, idx, *wire, details=True)
    expected = BASE["aggregate_teacher"](arm, idx, *wire)
    np.testing.assert_array_equal(actual, expected)


def _check_normalized_rows(wire, arm):
    for idx in range(6):
        actual, _ = AGG(arm, idx, *wire)
        assert np.isfinite(actual).all() and (actual >= 0).all()
        np.testing.assert_allclose(actual.sum(axis=1), 1, rtol=0, atol=1e-14)


def _check_constant_cosine_offset_invariance(wire):
    cos, mem, q, c = wire
    # Float encoded values isolate algebra; no uint8 wrap, rounding or clipping.
    shifted = [x.astype(float) + 127.5 * delta for x, delta in
               zip(cos, [0., .07, -.03, .04, -.02, .05], strict=True)]
    for arm in ("normexp_peers", "normexp_shuffled", "norm_only_peers"):
        for idx in range(6):
            before, _ = AGG(arm, idx, cos, mem, q, c)
            after, _ = AGG(arm, idx, shifted, mem, q, c)
            np.testing.assert_allclose(after, before, rtol=1e-13, atol=1e-14)
    raw_before, _ = AGG("esd_peers", 0, cos, mem, q, c)
    raw_after, _ = AGG("esd_peers", 0, shifted, mem, q, c)
    assert np.max(np.abs(raw_after - raw_before)) > 1e-5


def _check_settings_whitelist(wire):
    assert STUDY["SETTINGS"] == {
        "esd_self": (0., False), "esd_peers": (0., False),
        "normexp_peers": (1., True), "normexp_shuffled": (1., True),
        "norm_only_peers": (1., False), "weight_only_peers": (0., True),
        "half_norm_peers": (.5, True), "quarter_norm_peers": (.25, True)}
    with unittest.TestCase().assertRaises(KeyError):
        AGG("unknown_peers", 0, *wire)
    main = next(n for n in STUDY_TREE.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert any(isinstance(n, ast.If) and "Unknown or duplicate arm" in ast.unparse(n)
               and "not in SETTINGS" in ast.unparse(n.test) for n in main.body)


def _check_query_share_is_not_global_mass_ratio(wire):
    _, meta = AGG("normexp_peers", 0, *wire, details=True)
    prior = np.array(meta["heuristic_prior"])
    share = np.array(meta["mean_query_cos_share"])
    # beta=1 global mass ratio equals prior; mean per-query ratio generally differs.
    np.testing.assert_allclose(share.sum(), 1, rtol=0, atol=1e-14)
    assert np.max(np.abs(share - prior)) > 1e-4


def test_worker_restores_hook_in_finally():
    worker = next(n for n in STUDY_TREE.body if isinstance(n, ast.FunctionDef) and n.name == "worker")
    guarded = [n for n in ast.walk(worker) if isinstance(n, ast.Try)
               and "base.train_arm" in " ".join(ast.unparse(s) for s in n.body)]
    assert len(guarded) == 1
    assert ast.unparse(guarded[0].finalbody[0]) == "base.aggregate_teacher = saved"


def test_all_normalization_invariants():
    for arm in ("esd_self", "esd_peers"):
        for idx in range(6):
            _check_baseline_exact_equivalence(wire(), arm, idx)
    for arm in ("normexp_peers", "normexp_shuffled"):
        for idx in range(6):
            _check_normexp_equivalence(wire(), arm, idx)
    for arm in STUDY["SETTINGS"]:
        _check_normalized_rows(wire(), arm)
    _check_constant_cosine_offset_invariance(wire())
    _check_settings_whitelist(wire())
    _check_query_share_is_not_global_mass_ratio(wire())


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    def add(fn, *args):
        suite.addTest(unittest.FunctionTestCase(lambda: fn(*args),
            description=fn.__name__ + str(args[1:])))
    for arm in ("esd_self", "esd_peers"):
        for idx in range(6):
            add(_check_baseline_exact_equivalence, wire(), arm, idx)
    for arm in ("normexp_peers", "normexp_shuffled"):
        for idx in range(6):
            add(_check_normexp_equivalence, wire(), arm, idx)
    for arm in STUDY["SETTINGS"]:
        add(_check_normalized_rows, wire(), arm)
    for fn in (_check_constant_cosine_offset_invariance, _check_settings_whitelist,
               _check_query_share_is_not_global_mass_ratio):
        add(fn, wire())
    add(test_worker_restores_hook_in_finally)
    return suite


if __name__ == "__main__":
    unittest.main()
