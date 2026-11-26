import numpy as np
import torch  # Match runner: load Torch before executing any NumPy BLAS work.

from experiments.external_pilot import cost
from experiments.public_scaling import head, certification


def test_numpy_matmul_forward_and_backward_counts_dense_macs():
    x = np.arange(12, dtype=float).reshape(3, 4)
    w = np.arange(8, dtype=float).reshape(2, 4)
    b = np.zeros(2)
    y = np.array([0, 1, 0])
    with cost.NumpyMatmulCounter(head) as counter:
        xx, ww, bb = counter.prepare((x, w, b))
        loss, dw, db = head.ce_loss_grad(xx, y, ww, bb)
        assert np.isfinite(loss)
        assert dw.shape == ww.shape and db.shape == bb.shape
    # Forward score, p.T @ x backward, and probabilities' repeated forward.
    assert counter.snapshot.macs == 3 * (3 * 2 * 4)
    assert counter.snapshot.flops == 2 * counter.snapshot.macs


def test_certification_replay_count_and_state_match_plain_execution():
    x = np.arange(20, dtype=float).reshape(5, 4) / 10
    w0 = np.arange(12, dtype=float).reshape(3, 4) / 10
    w1 = w0 + .01
    b = np.zeros(3)
    edges = np.array([[0, 1], [2, 4]], dtype=np.uint32)
    plain = certification.RelationGenerator(x, w0, b, edges, "relation")
    # Use one shared counter for the full isolated replay.
    counter = cost.NumpyMatmulCounter(certification)
    with counter:
        counted = certification.RelationGenerator(counter.prepare(x), counter.prepare(w0),
                                                   counter.prepare(b), edges, "relation")
        got, _ = counted.generate(counter.prepare(w1), counter.prepare(b))
    expected, _ = plain.generate(w1, b)
    np.testing.assert_array_equal(got, expected)
    assert counter.snapshot.calls >= 1
    assert counter.snapshot.macs > 0


def test_torch_dispatch_counts_forward_and_backward_when_available():
    torch = __import__("pytest").importorskip("torch")
    x = torch.randn(3, 4, requires_grad=True)
    w = torch.randn(2, 4, requires_grad=True)
    with cost.TorchMatmulCounter() as counter:
        (x @ w.T).sum().backward()
    assert counter.snapshot.macs == 3 * 3 * 2 * 4
    assert counter.snapshot.flops == 2 * counter.snapshot.macs


def test_unified_counter_torch_snapshot_is_numeric_and_only_counts_in_context():
    torch = __import__("pytest").importorskip("torch")
    x = torch.randn(3, 4)
    w = torch.randn(4, 2)
    counter = cost.CostCounter()
    with counter:
        x @ w
    assert counter.snapshot() == {"macs": 24, "flops": 48, "calls": 1}


def test_einsum_excludes_uninstrumented_library_work_and_context_outside():
    counter=cost.CostCounter()
    class Holder:pass
    obj=Holder();obj.x=np.ones((3,4));counter.prepare(obj)
    with counter:
        np.einsum('ij,ij->i',np.ones((3,4)),np.ones((3,4)))
        assert counter.snapshot()['macs']==0
        np.einsum('ij,ij->i',obj.x,obj.x)
    assert counter.snapshot()['macs']==12
    obj.x @ np.ones((4,2))
    assert counter.snapshot()['macs']==12
