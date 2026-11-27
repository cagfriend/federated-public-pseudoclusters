"""Support-aware aggregation tests; no experiment training."""
import numpy as np
from experiments.relation_research.coverage_aware_study import aggregate_supported,raw_aggregate,support_wire_bound
from experiments.mnist_cold_start.run import config


def example():
    r=np.random.default_rng(6)
    cos=[r.integers(80,250,(4,6),dtype=np.uint8) for _ in range(6)]
    mem=[r.integers(0,256,(12,10),dtype=np.uint8) for _ in range(6)]
    s=[np.full(12,255,dtype=np.uint8) for _ in range(6)]
    q=np.arange(4);c=np.tile(np.arange(6,12),(4,1))
    return cos,mem,s,q,c


def test_off_is_exact_original():
    cos,mem,s,q,c=example()
    for own in [True,False]:
        a=aggregate_supported('off',0,cos,mem,s,q,c,own)
        b=raw_aggregate('esd_self' if own else 'esd_peers',0,cos,mem,q,c)
        np.testing.assert_array_equal(a,b)


def test_all_supported_preserves_raw_evidence():
    cos,mem,s,q,c=example()
    for mode in ['co','all']:
        a=aggregate_supported(mode,0,cos,mem,s,q,c)
        b=raw_aggregate('esd_peers',0,cos,mem,q,c)
        np.testing.assert_allclose(a,b,atol=1e-14,rtol=0)


def test_zero_support_has_finite_fallback():
    cos,mem,s,q,c=example();s=[np.zeros(12,dtype=np.uint8) for _ in s]
    for mode in ['co','all','anchor']:
        for own in [True,False]:
            a=aggregate_supported(mode,0,cos,mem,s,q,c,own)
            assert np.isfinite(a).all();np.testing.assert_allclose(a.sum(axis=1),1)


def test_self_does_not_consume_other_clients():
    cos,mem,s,q,c=example()
    for mode in ['off','co','all','anchor']:
        a=aggregate_supported(mode,0,cos,mem,s,q,c,True)
        cos2=[cos[0]]+[np.zeros_like(x) for x in cos[1:]]
        mem2=[mem[0]]+[np.zeros_like(x) for x in mem[1:]]
        s2=[s[0]]+[np.zeros_like(x) for x in s[1:]]
        b=aggregate_supported(mode,0,cos2,mem2,s2,q,c,True)
        np.testing.assert_array_equal(a,b)


def test_protocol_adds_only_confidence_vector():
    assert support_wire_bound(dict(config(1501,False),rounds=300))==95627510
