"""Existing MNIST MLP baseline adaptations under the ESD comparison protocol.
Algorithms are not changed to fit ESD's 120 MB limit. CompactWire is lossless on
all consumed tensors; assessment uses the same private-fit KMeans seed as ESD.
"""
import copy
import time
import numpy as np
import torch
from unittest.mock import patch
from experiments.external_pilot import common
from experiments.external_pilot.hetero import Hetero
from experiments.external_pilot.fedmkd import FedMKD
from experiments.external_pilot.evaluate import scores
from experiments.mnist_external_comparison.data import GraySSLModel,augment_digits
from experiments.mnist_external_comparison.wire import CompactWire
from experiments.mnist_cold_start.run import evaluation_rounds
from experiments.mnist_trainable_relations.engine import fit_clusters

METHODS=('Hetero-SSFL','FedMKD')


def effective_config(cfg,method):
    if method not in METHODS:raise ValueError('Unknown external baseline')
    result=dict(cfg)
    if method=='FedMKD':
        for key,value in dict(gamma=.9,temperature=.2,ema_decay=.99,alignment_steps=1,global_width=256).items():
            result.setdefault(key,value)
    return result


def make(method,models,cfg,wire):
    if method=='Hetero-SSFL':return Hetero(models,cfg,wire)
    if method=='FedMKD':return FedMKD(models,cfg,wire)
    raise ValueError('Unknown baseline: '+method)


@torch.no_grad()
def assess(algorithm,private,assessment,cfg):
    test=algorithm.representations(assessment['test'])
    clients=[]
    for i,x in enumerate(private):
        features=algorithm.representations(x)[i].double().numpy()
        prediction=fit_clusters(features,cfg,i).predict(test[i].double().numpy())
        clients.append(dict(client=i,encoder=scores(assessment['truth'].numpy(),prediction,cfg['classes']),native=None))
    return clients


def train_external(method,seed,partition,cfg,models,inputs,assessment):
    cfg=effective_config(cfg,method)
    local_models=copy.deepcopy(models)
    initial=dict(encoder=common.model_digest([m.encoder for m in local_models]))
    initial_full_model_digest=common.model_digest(local_models)
    wire=CompactWire(cfg)
    rows=[];evaluations=[]
    with patch.object(common,'SSLModel',GraySSLModel),patch.object(common,'augment',augment_digits):
        torch.manual_seed(seed);np.random.seed(seed)
        algorithm=make(method,local_models,cfg,wire)
        if any(m.encoder.linear.in_features!=784 for m in algorithm.models):raise ValueError('External baseline is not MNIST grayscale')
        if hasattr(algorithm,'global_model') and algorithm.global_model.encoder.linear.in_features!=784:
            raise ValueError('FedMKD global model is not MNIST grayscale')
        def evaluate(rnd):
            evaluations.append(dict(round=rnd,clients=assess(algorithm,inputs['private'],assessment,cfg),traffic=wire.snapshot()))
        evaluate(0)
        setup=wire.snapshot()['total_bytes']
        previous=wire.snapshot()
        for rnd in range(1,cfg['rounds']+1):
            start=time.perf_counter()
            stats=algorithm.round(inputs['private'],inputs['public'],seed,rnd)
            elapsed=time.perf_counter()-start
            if any(not torch.isfinite(t).all() for m in algorithm.models for t in m.state_dict().values()):
                raise ValueError('Nonfinite external model')
            current=wire.snapshot()
            delta={k:current[k]-previous[k] for k in ('up_bytes','down_bytes','total_bytes')}
            if delta['total_bytes']!=delta['up_bytes']+delta['down_bytes']:raise ValueError('External wire ledger unbalanced')
            rows.append(dict(round=rnd,schedule=None,traffic=current,traffic_delta=delta,seconds=elapsed,stats=stats))
            previous=current
            regular=rnd in evaluation_rounds(cfg['rounds'])
            # Observe the last affordable round before the next fixed-size baseline exchange crosses the budget.
            boundary=current['total_bytes'] < cfg['max_bytes'] <= current['total_bytes']+delta['total_bytes']
            if regular or boundary:evaluate(rnd)
            if rnd%25==0 or rnd==cfg['rounds']:
                print(f'{seed} {partition} {method} {rnd}/{cfg["rounds"]}',flush=True)
        final=wire.snapshot()
        if setup+sum(r['traffic_delta']['total_bytes'] for r in rows)!=final['total_bytes']:
            raise ValueError('External cumulative ledger failed')
    return dict(case=dict(seed=seed,partition=partition,arm=method),initial=initial,
                initial_full_model_digest=initial_full_model_digest,config=cfg,rows=rows,evaluations=evaluations,
                traffic=final,wire_layouts=wire.layouts,budget_enforced=False,
                evaluation='Private-fit KMeans; same seed+101*client as ESD; native head is not defined',
                adaptation='Existing MNIST MLP adaptation, not original ResNet/VGG paper reproduction')


def audit_lossless_transport(method,cfg,models,inputs,rounds=2):
    cfg=effective_config(cfg,method)
    traces=[];traffic=[]
    with patch.object(common,'SSLModel',GraySSLModel),patch.object(common,'augment',augment_digits):
        for wire in (common.Wire(),CompactWire(cfg)):
            torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
            algorithm=make(method,copy.deepcopy(models),cfg,wire)
            trace=[]
            for rnd in range(1,rounds+1):
                stats=algorithm.round(inputs['private'],inputs['public'],cfg['seed'],rnd)
                global_hash=common.model_digest([algorithm.global_model]) if hasattr(algorithm,'global_model') else None
                trace.append((stats,common.model_digest(algorithm.models),global_hash))
            traces.append(trace);traffic.append(wire.snapshot())
    if traces[0]!=traces[1]:raise ValueError('Lossless wire changed baseline training')
    return dict(method=method,rounds=rounds,identical_training=True,original_wire=traffic[0],compact_wire=traffic[1])
