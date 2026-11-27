"""Entry-point and budget checks; never execute model optimisation."""
import sys
import pytest
from experiments.relation_research.validated_distill import wire_upper_bound,select_arms,main
from experiments.mnist_cold_start.run import config


def test_pinned_300_round_bound():
    for seed in (1501,1502):
        cfg=dict(config(seed,False),rounds=300)
        assert wire_upper_bound(cfg)==94835510
        assert wire_upper_bound(cfg)<120000000


def test_matched_esd_controls():
    assert select_arms('esd')==['qflesd_1e3_self','qflesd_1e3_peers']
    assert select_arms('esd',negative=True)[-1]=='qflesd_1e3_shuffled'
    assert select_arms('mixed')==['softw_self','mix_4s_peers']
    assert select_arms('normexp')==['esd_self','normexp_peers']
    assert select_arms('normexp',include_esd=True,external=('Hetero-SSFL','FedMKD'))==['esd_self','qflesd_1e3_peers','normexp_peers','Hetero-SSFL','FedMKD']


def test_budget_proof_rejects_different_architecture():
    cfg=dict(config(1501,False),widths=[32]*6,rounds=300)
    with pytest.raises(ValueError):wire_upper_bound(cfg)


def test_no_implicit_full_training(monkeypatch,tmp_path):
    out=tmp_path/'not_created'
    monkeypatch.setattr(sys,'argv',['validated_distill','--rounds','101','--data-dir',str(tmp_path/'data'),'--output',str(out)])
    with pytest.raises(SystemExit) as exc:main()
    assert exc.value.code==2
    assert not out.exists()
