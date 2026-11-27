"""Pseudo-label-only leave-one-out routing; truth is used only for scoring."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from experiments.external_pilot.prepare import read,write,sha
from experiments.external_pilot.evaluate import scores
from experiments.mnist_external_comparison.run import save_csv


def routed_predictions(public,test,labels_by_source):
    names=['balanced_local','balanced_self','balanced_peer','balanced_mix']
    reference=labels_by_source[names[0]]
    aligned=[]
    for name in names:
        labels=labels_by_source[name]
        contingency=np.zeros((10,10))
        np.add.at(contingency,(reference,labels),1)
        rows,cols=linear_sum_assignment(-contingency)
        mapping=np.zeros(10,dtype=int);mapping[cols]=rows
        aligned.append(mapping[labels])
    distance=(public**2).sum(axis=1)[:,None]+(public**2).sum(axis=1)[None,:]-2*public@public.T
    bandwidth=max(float(np.median(distance[np.triu_indices(len(public),1)])),1e-8)
    kernel=np.exp(-distance.clip(0)/bandwidth)
    query=(test**2).sum(axis=1)[:,None]+(public**2).sum(axis=1)[None,:]-2*test@public.T
    cross=np.exp(-query.clip(0)/bandwidth)
    inverse=np.linalg.solve(kernel+.1*np.eye(len(kernel)),np.eye(len(kernel)))
    target=np.concatenate([np.eye(10)[labels] for labels in aligned],axis=1)
    coefficients=inverse@target
    loo=target-coefficients/np.diag(inverse)[:,None]
    prediction=cross@coefficients
    candidates=np.stack([prediction[:,i*10:(i+1)*10] for i in range(4)])
    quality=np.zeros((4,10));overall=np.zeros(4)
    for i,labels in enumerate(aligned):
        correct=loo[:,i*10:(i+1)*10].argmax(axis=1)==labels
        overall[i]=correct.mean()
        for c in range(10):quality[i,c]=correct[labels==c].mean()
    local_global=int(overall[:2].argmax())
    best_remote=2+int(overall[2:].argmax())
    global_winner=best_remote if overall[best_remote]>overall[local_global]+.02 else local_global
    local_classes=quality[:2].argmax(axis=0)
    remote_classes=2+quality[2:].argmax(axis=0)
    selected=local_classes.copy()
    for c in range(10):
        if quality[remote_classes[c],c] > quality[local_classes[c],c]+.05:
            selected[c]=remote_classes[c]
    class_local=np.stack([candidates[local_classes[c],:,c] for c in range(10)],axis=1)
    class_global=np.stack([candidates[selected[c],:,c] for c in range(10)],axis=1)
    def soft(indices):
        weight=np.exp(6*quality[indices]);weight/=weight.sum(axis=0,keepdims=True)
        return (candidates[indices]*weight[:,None,:]).sum(axis=0)
    return dict(local_global=candidates[local_global].argmax(axis=1),federated_global=candidates[global_winner].argmax(axis=1),local_class=class_local.argmax(axis=1),federated_class=class_global.argmax(axis=1),local_soft=soft([0,1]).argmax(axis=1),federated_soft=soft([0,1,2,3]).argmax(axis=1)),dict(overall=overall.tolist(),quality=quality.tolist(),global_winner=names[global_winner],remote_classes=int((selected>=2).sum()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):p.error('Use an empty output')
    receipt=read(a.input/'completed.json')
    manifest=dict(input=str(a.input),input_sha256=sha(a.input/'completed.json'),source_sha256=sha(Path(__file__)),alpha=.1,class_gate=.05,global_gate=.02,soft_temperature=6,note='Public pseudo-label LOO routing only; no access to truth before final scoring.')
    write(a.output/'manifest.json',manifest)
    rows=[];diagnostics={}
    with threadpool_limits(1):
        for name,expected in receipt['runs'].items():
            if not name.endswith('.npz'):continue
            path=a.input/'runs'/name
            if sha(path)!=expected:raise ValueError('Cache hash mismatch')
            seed,partition=name.removeprefix('features_').removesuffix('.npz').split('_',1)
            cache=np.load(path,allow_pickle=False)
            for client in range(6):
                sources={name:cache[f'{key}_{client}'] for name,key in [('balanced_local','balanced_local'),('balanced_self','balanced_self_labels'),('balanced_peer','balanced_peer_labels'),('balanced_mix','balanced_mix_labels')]}
                predictions,diag=routed_predictions(cache[f'public_{client}'],cache[f'test_{client}'],sources)
                diagnostics[f'{seed}_{partition}_{client}']=diag
                for method,prediction in predictions.items():rows.append(dict(seed=seed,partition=partition,client=client,method=method,**scores(cache['truth'],prediction,10)))
            print('Routed',name,flush=True)
    save_csv(a.output/'routers.csv',rows,list(rows[0]));write(a.output/'diagnostics.json',diagnostics)
    write(a.output/'completed.json',dict(manifest_sha256=sha(a.output/'manifest.json'),report_sha256=sha(a.output/'routers.csv')))


if __name__=='__main__':main()
