"""Projection math and private-probe isolation; no experiment training."""
import torch
from types import SimpleNamespace
from experiments.relation_research.private_preserving_study import project_actual_step,reconstruction_gradient,ARMS


def test_actual_step_conflict_is_removed():
    p=torch.nn.Parameter(torch.tensor([1.,1.]))
    detail=project_actual_step([p],[torch.zeros(2)],[torch.tensor([1.,0.])])
    assert detail['corrected']
    assert torch.equal(p,torch.tensor([0.,1.]))
    assert abs(detail['dot_after'])<1e-8
    assert detail['update_norm_after']<=detail['update_norm_before']


def test_compatible_step_is_bitwise_preserved():
    p=torch.nn.Parameter(torch.tensor([-1.,1.]));old=p.detach().clone()
    detail=project_actual_step([p],[torch.zeros(2)],[torch.tensor([1.,0.])])
    assert not detail['corrected'];assert torch.equal(p,old)


def test_zero_private_gradient_is_noop():
    p=torch.nn.Parameter(torch.tensor([1.,2.]));old=p.detach().clone()
    detail=project_actual_step([p],[torch.zeros(2)],[torch.zeros(2)])
    assert not detail['corrected'];assert torch.equal(p,old)


def test_probe_does_not_replace_public_gradients():
    torch.manual_seed(3)
    encoder=SimpleNamespace(linear=torch.nn.Linear(3,2))
    encoder.parameters=encoder.linear.parameters
    client=SimpleNamespace(model=SimpleNamespace(encoder=encoder),decoder=torch.nn.Linear(2,3))
    for p in encoder.parameters():p.grad=torch.ones_like(p)
    gradients,loss=reconstruction_gradient(client,torch.rand(4,3))
    assert loss>=0 and len(gradients)==2
    assert all(torch.equal(p.grad,torch.ones_like(p)) for p in encoder.parameters())
    assert all(p.grad is None for p in client.decoder.parameters())


def test_all_new_modes_have_matched_self_controls():
    for prefix in ['qflesd_public','qflesd_project','qflesd_public_project']:
        assert prefix+'_self' in ARMS and prefix+'_peers' in ARMS
