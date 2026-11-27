"""CPU-only mechanism checks; never import or execute experiment training."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent


def _load_functions(path, names):
    # Isolate actual source functions from dataset/model/CLI import side effects.
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    temperature = next(n.value.value for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "TEMPERATURE" for t in n.targets))
    namespace = {"np": np, "TEMPERATURE": temperature}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


MECHANISM = _load_functions(HERE / "run.py", {"distribution", "teacher_from_wire", "wire_scores", "aggregate"})
ORIGINAL = _load_functions(HERE.parent / "mnist_dense_teacher" / "run.py", {"distribution", "teacher_from_wire"})


@pytest.fixture
def wire():
    rng = np.random.default_rng(4823)
    cosine = rng.integers(0, 256, size=(3, 4), dtype=np.uint8)
    membership = rng.integers(0, 256, size=(7, 3), dtype=np.uint8)
    membership[0] = 0  # Quantized zero-total row must use the uniform fallback.
    membership[5] = 0
    return cosine, membership, np.array([0, 1, 2]), np.array([[3, 4, 5, 6]] * 3)


@pytest.mark.parametrize("variant", ["baseline", "baseline_stop"])
def test_baseline_wire_matches_original(wire, variant):
    expected = ORIGINAL["teacher_from_wire"](*wire)
    actual = MECHANISM["wire_scores"](*wire, variant)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(actual.sum(axis=1), 1, atol=1e-14)


@pytest.mark.parametrize("variant", ["exp", "exp_stop"])
def test_exp_self_aggregate_equals_baseline_probability(wire, variant):
    evidence = MECHANISM["wire_scores"](*wire, variant)
    actual = MECHANISM["aggregate"]([evidence], 0, "self", variant)
    expected = ORIGINAL["teacher_from_wire"](*wire)
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize("variant", ["baseline", "baseline_stop", "exp", "exp_stop"])
@pytest.mark.parametrize("scope", ["self", "ensemble"])
def test_aggregated_rows_are_normalized(wire, variant, scope):
    cosine, membership, queries, candidates = wire
    scores = [MECHANISM["wire_scores"](np.roll(cosine, i, axis=1), membership, queries, candidates, variant)
              for i in range(3)]
    for index in range(3):
        result = MECHANISM["aggregate"](scores, index, scope, variant)
        assert np.isfinite(result).all()
        assert (result >= 0).all()
        np.testing.assert_allclose(result.sum(axis=1), 1, rtol=0, atol=1e-14)
        if scope == "ensemble" and not variant.startswith("exp"):
            np.testing.assert_array_equal(result, np.mean([s for j, s in enumerate(scores) if j != index], axis=0))


def test_exp_ensemble_preserves_two_clients_evidence_strength():
    queries = np.array([0])
    candidates = np.array([[1, 2]])
    membership = np.zeros((3, 2), dtype=np.uint8)  # Same uniform co-membership for both.
    strong = np.array([[255, 230]], dtype=np.uint8)
    weak = np.array([[0, 25]], dtype=np.uint8)
    evidence = [MECHANISM["wire_scores"](c, membership, queries, candidates, "exp")
                for c in (strong, weak)]
    # Ensemble excludes the recipient: slot 0 is deliberately irrelevant;
    # precisely two contributing teachers occupy slots 1 and 2.
    actual = MECHANISM["aggregate"]([evidence[0], *evidence], 0, "ensemble", "exp")
    per_client_mean = np.mean([ORIGINAL["teacher_from_wire"](c, membership, queries, candidates)
                               for c in (strong, weak)], axis=0)
    np.testing.assert_allclose(per_client_mean, [[0.5, 0.5]], atol=1e-14)
    assert actual[0, 0] > 0.68
    assert np.max(np.abs(actual - per_client_mean)) > 0.18
    a = evidence[0][0] + evidence[1][0]
    b = evidence[0][1] + evidence[1][1]
    np.testing.assert_allclose(actual, 0.5 * a / a.sum(axis=1, keepdims=True)
                               + 0.5 * b / b.sum(axis=1, keepdims=True), atol=1e-14)


def _actual_logits(z, qindex, cindex, variant):
    tree = ast.parse((HERE / "run.py").read_text(encoding="utf-8"))
    train = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")
    statements = [n for n in ast.walk(train) if isinstance(n, ast.Assign)
                  and any(isinstance(t, ast.Name) and (t.id == "logits" or (t.id == "keys" and isinstance(n.value, ast.IfExp))) for t in n.targets)]
    assert len(statements) == 2
    statements.sort(key=lambda n: n.lineno)
    namespace = dict(z=z, qindex=qindex, cindex=cindex, variant=variant, TEMPERATURE=MECHANISM["TEMPERATURE"])
    exec(compile(ast.Module(body=statements, type_ignores=[]), str(HERE / "run.py"), "exec"), namespace)
    return namespace["logits"]


@pytest.mark.parametrize("overlap", [False, True])
def test_stopped_key_forward_and_backward_mathematics(overlap):
    z0 = torch.tensor([[0.2, -0.4], [0.7, 0.3], [-0.5, 0.6]], dtype=torch.float64)
    qindex = np.array([0])
    cindex = np.array([[0, 2] if overlap else [1, 2]])
    teacher = torch.tensor([[0.35, 0.65]], dtype=torch.float64)
    z_full = z0.clone().requires_grad_()
    z_stop = z0.clone().requires_grad_()
    full = _actual_logits(z_full, qindex, cindex, "exp")
    stopped = _actual_logits(z_stop, qindex, cindex, "exp_stop")
    torch.testing.assert_close(stopped, full, rtol=0, atol=0)
    loss_full = F.kl_div(F.log_softmax(full, dim=1), teacher, reduction="batchmean")
    loss_stop = F.kl_div(F.log_softmax(stopped, dim=1), teacher, reduction="batchmean")
    torch.testing.assert_close(loss_stop, loss_full, rtol=0, atol=0)
    loss_full.backward()
    loss_stop.backward()
    delta = (full.detach().softmax(dim=1) - teacher) / MECHANISM["TEMPERATURE"]
    expected_query = torch.zeros_like(z0)
    expected_query[0] = (delta[..., None] * z0[cindex]).sum(dim=1)[0]
    expected_key = torch.zeros_like(z0)
    for column, key_id in enumerate(cindex[0]):
        expected_key[key_id] += delta[0, column] * z0[0]
    torch.testing.assert_close(z_stop.grad, expected_query, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(z_full.grad, expected_query + expected_key, rtol=1e-13, atol=1e-14)
    assert torch.linalg.vector_norm(expected_query) > 0
    assert torch.linalg.vector_norm(expected_key) > 0
    # Overlap retains query-role gradients, but suppresses the same row's key-role term.
    assert torch.count_nonzero(z_stop.grad[1:]) == 0
