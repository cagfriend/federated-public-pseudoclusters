import numpy as np

from experiments.head_initialization.probes import distribution


def test_distribution_hard_soft_and_labels():
    x = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    w = np.array([[2., 0.], [0., 2.], [-2., 0.]])
    b = np.zeros(3)
    result = distribution(x, w, b, 3, labels=np.array([0, 1, 2]))
    assert result['counts'] == [1, 1, 1]
    assert result['occupied'] == 3 and result['empty'] == 0
    assert result['privatepseudo_fit'] == 1.
    assert result['largest'] == 1 / 3
    assert 0 < result['maxprob_mean'] <= 1
    assert 0 <= result['entropy_mean'] <= np.log(3)
    assert result['top1_top2_logit_margin_mean'] >= 0
    assert result['top1_top2_prob_margin_mean'] >= 0


def test_exact_tie_matches_numpy_argmax():
    # NumPy argmax chooses the first maximal class; the diagnostic must match it.
    result = distribution(np.array([[1.]]), np.array([[1.], [1.]]), np.zeros(2), 2)
    assert result['counts'] == [1, 0]


def test_distribution_rejects_mismatched_labels():
    try:
        distribution(np.ones((2, 1)), np.ones((2, 1)), np.zeros(2), 2, labels=np.zeros(1))
    except ValueError as exc:
        assert 'different lengths' in str(exc)
    else:
        raise AssertionError('expected mismatched labels to fail')
