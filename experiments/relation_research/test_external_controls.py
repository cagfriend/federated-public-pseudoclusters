"""External-control policy, grayscale adaptation and lossless transport tests."""
import numpy as np
import pytest
import torch
from unittest.mock import patch
from experiments.relation_research import external_controls as controls
from experiments.relation_research.validated_distill import select_arms,save_comparison_reports
from experiments.mnist_external_comparison.data import GraySSLModel


def toy():
    torch.manual_seed(17)
    models=[GraySSLModel(32),GraySSLModel(32)]
    cfg=dict(seed=17,public_size=16,classes=2,local_batch=4,public_batch=4,public_steps=2,
             lr=.001,alignment_weight=1.,global_width=32,device='cpu',rounds=1,max_bytes=120000000)
    inputs=dict(private=[torch.rand(8,784),torch.rand(12,784)],public=torch.rand(16,784))
    return cfg,models,inputs


def test_external_selection():
    assert select_arms('esd',external=controls.METHODS)==['qflesd_1e3_self','qflesd_1e3_peers','Hetero-SSFL','FedMKD']


def test_unknown_baseline_rejected():
    with pytest.raises(ValueError):controls.make('unknown',[],{},None)


def test_fedmkd_global_grayscale():
    cfg,models,inputs=toy()
    with patch.object(controls.common,'SSLModel',GraySSLModel):
        model=controls.make('FedMKD',models,cfg,controls.CompactWire(cfg))
    assert model.global_model.encoder.linear.in_features==784


@pytest.mark.parametrize('method',controls.METHODS)
def test_transport_preserves_baseline_training(method):
    cfg,models,inputs=toy()
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):result=controls.audit_lossless_transport(method,cfg,models,inputs,rounds=1)
    assert result['identical_training']
    assert result['compact_wire']['total_bytes']>0


def test_uniform_kmeans_seed_and_native_absence(monkeypatch):
    class Algorithm:
        def representations(self,x):return [x]
    seen=[]
    class Fit:
        def predict(self,x):
            assert x.dtype==np.float64
            return np.zeros(len(x),dtype=int)
    def fit(x,cfg,i):
        seen.append((cfg['seed'],i,x.dtype))
        return Fit()
    monkeypatch.setattr(controls,'fit_clusters',fit)
    result=controls.assess(Algorithm(),[torch.rand(4,3)],dict(test=torch.rand(2,3),truth=torch.zeros(2,dtype=torch.long)),dict(seed=19,classes=2))
    assert seen==[(19,0,np.dtype('float64'))]
    assert result[0]['native'] is None


def test_external_budget_not_enforced(monkeypatch):
    cfg,models,inputs=toy()
    class FakeAlgorithm:
        def __init__(self,models,wire):self.models=models;self.wire=wire
        def representations(self,x):return [m.encode(x) for m in self.models]
        def round(self,*args):
            self.wire.total+=130000000;self.wire.up+=130000000
            return dict(fake_policy_check=True)
    monkeypatch.setattr(controls,'make',lambda method,models,cfg,wire:FakeAlgorithm(models,wire))
    assessment=dict(test=torch.rand(8,784),truth=torch.arange(8)%2)
    result=controls.train_external('Hetero-SSFL',17,'iid',cfg,models,inputs,assessment)
    assert result['traffic']['total_bytes']>cfg['max_bytes']
    assert result['budget_enforced'] is False


def test_acc_bytes_pairing(tmp_path):
    rows=[]
    for arm,acc,byte in [('qflesd_1e3_self',.5,0),('qflesd_1e3_peers',.55,90000000),('FedMKD',.52,2000000000)]:
        rows.append(dict(seed=1,partition='iid',arm=arm,round=300,encoder_acc=acc,encoder_worst=acc-.1,
                         encoder_nmi=.2,encoder_ari=.1,native_acc=None if arm=='FedMKD' else .3,
                         bytes=byte,within_byte_limit=byte<120000000))
    paths=save_comparison_reports(tmp_path,rows,[r['arm'] for r in rows],'esd')
    assert set(paths)=={'paired.csv','summary.csv','budget_comparison.csv'}
    import csv
    pairs=list(csv.DictReader((tmp_path/'paired.csv').open(encoding='utf-8-sig')))
    fed=next(r for r in pairs if r['baseline']=='FedMKD')
    assert float(fed['acc_delta_pp'])==pytest.approx(3)
    assert int(fed['bytes_saved'])==1910000000


def test_external_budget_boundary_is_observed_not_stopped(monkeypatch):
    cfg,models,inputs=toy();cfg['rounds']=3
    class FakeAlgorithm:
        def __init__(self,models,wire):self.models=models;self.wire=wire
        def representations(self,x):return [m.encode(x) for m in self.models]
        def round(self,*args):
            self.wire.total+=40000000;self.wire.up+=40000000
            return dict(policy_check=True)
    monkeypatch.setattr(controls,'make',lambda method,models,cfg,wire:FakeAlgorithm(models,wire))
    assessment=dict(test=torch.rand(8,784),truth=torch.arange(8)%2)
    result=controls.train_external('Hetero-SSFL',17,'iid',cfg,models,inputs,assessment)
    assert len(result['rows'])==3
    assert result['traffic']['total_bytes']==120000000
    assert [p['round'] for p in result['evaluations']]==[0,1,2,3]


def test_budget_report_uses_last_observation_not_best_accuracy(tmp_path):
    rows=[]
    for rnd,acc,byte in [(0,.6,0),(10,.5,70000000),(20,.8,140000000)]:
        rows.append(dict(seed=1,partition='iid',arm='FedMKD',round=rnd,encoder_acc=acc,encoder_worst=acc-.1,
                         encoder_nmi=.2,encoder_ari=.1,native_acc=None,bytes=byte,within_byte_limit=byte<120000000))
    save_comparison_reports(tmp_path,rows,['FedMKD'],'esd')
    import csv
    row=next(csv.DictReader((tmp_path/'budget_comparison.csv').open(encoding='utf-8-sig')))
    assert row['last_under_budget_round']=='10'
    assert float(row['last_under_budget_acc_pct'])==50
    assert row['full_round']=='20'
