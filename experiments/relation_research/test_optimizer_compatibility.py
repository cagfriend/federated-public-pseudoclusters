"""Decoder repair must not update encoder/head or encoder Adam state."""
import copy
from types import SimpleNamespace
import numpy as np
import torch
from experiments.relation_research.optimizer_compatibility_study import repair_decoder


def test_decoder_repair_keeps_encoder_head_and_encoder_state():
    torch.manual_seed(7)
    encoder=SimpleNamespace(linear=torch.nn.Linear(3,2))
    encoder.parameters=encoder.linear.parameters
    client=SimpleNamespace(model=SimpleNamespace(encoder=encoder),decoder=torch.nn.Linear(2,3),head=torch.nn.Linear(2,2))
    params=list(encoder.parameters())+list(client.decoder.parameters())
    client.reconstruction_optimizer=torch.optim.Adam(params,lr=.001)
    x=torch.rand(8,3)
    h=torch.relu(encoder.linear(x));loss=torch.nn.functional.mse_loss(torch.sigmoid(client.decoder(h)),x)
    loss.backward();client.reconstruction_optimizer.step()
    enc=[p.detach().clone() for p in encoder.parameters()];head=[p.detach().clone() for p in client.head.parameters()]
    states=[copy.deepcopy(client.reconstruction_optimizer.state[p]) for p in encoder.parameters()]
    metrics=repair_decoder(client,x,[np.arange(4),np.arange(4,8)])
    assert metrics['decoder_steps']==2
    for p,old,state in zip(encoder.parameters(),enc,states):
        assert torch.equal(p,old)
        assert p.grad is None
        now=client.reconstruction_optimizer.state[p]
        for key in state:
            if torch.is_tensor(state[key]):assert torch.equal(state[key],now[key])
            else:assert state[key]==now[key]
    for p,old in zip(client.head.parameters(),head):assert torch.equal(p,old)
