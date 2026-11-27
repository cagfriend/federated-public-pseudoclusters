"""Offline pseudo-label readout comparison on saved short-run features.
No encoder optimisation. Truth is used only by the final scoring function.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.external_pilot.evaluate import scores
from experiments.external_pilot.prepare import write,sha
from experiments.mnist_external_comparison.run import save_csv
from experiments.relation_research.balanced_prototypes import prototype_predict,neighbor_predict


def predict_readouts(public,test,labels):
    y=np.eye(10)[labels]
    mean=public.mean(axis=0,keepdims=True)
    x,t=public-mean,test-mean
    gram=x.T@x
    regulariser=.1*np.trace(gram)/len(gram)+1e-8
    weights=np.linalg.solve(gram+regulariser*np.eye(len(gram)),x.T@(y-y.mean(axis=0)))
    ridge=(t@weights+y.mean(axis=0)).argmax(axis=1)
    centers=np.stack([x[labels==k].mean(axis=0) if np.any(labels==k) else np.zeros(x.shape[1]) for k in range(10)])
    residual=x-centers[labels]
    cov=residual.T@residual/len(x)
    shrink=.2
    cov=(1-shrink)*cov+(shrink*np.trace(cov)/len(cov)+1e-8)*np.eye(len(cov))
    discriminants=np.linalg.solve(cov,centers.T)
    lda=(t@discriminants-.5*np.sum(centers.T*discriminants,axis=0)).argmax(axis=1)
    distances=(public**2).sum(axis=1)[:,None]+(public**2).sum(axis=1)[None,:]-2*public@public.T
    scale=max(float(np.median(distances[np.triu_indices(len(public),1)])),1e-8)
    kernel=np.exp(-distances.clip(0)/scale)
    query=(test**2).sum(axis=1)[:,None]+(public**2).sum(axis=1)[None,:]-2*test@public.T
    cross=np.exp(-query.clip(0)/scale)
    krr=(cross@np.linalg.solve(kernel+.1*np.eye(len(kernel)),y)).argmax(axis=1)
    return dict(centroid=prototype_predict(public,test,labels,False),knn8=neighbor_predict(public,test,labels,8),ridge=ridge,lda20=lda,rbf_ridge=krr)


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out=a.output.resolve()
    if out.exists() and any(out.iterdir()):p.error('New empty output required')
    receipt=json.loads((a.input/'completed.json').read_text())
    names=[n for n in receipt['runs'] if n.endswith('.npz')]
    manifest=dict(source_sha256=sha(Path(__file__)),input_receipt_sha256=sha(a.input/'completed.json'),input=str(a.input),methods=['centroid','knn8','ridge','lda20','rbf_ridge'],note='Offline readout only; no encoder or teacher updates. Labels are unsupervised assignments; ground truth only used in scores.')
    write(out/'manifest.json',manifest)
    rows=[]
    with threadpool_limits(1):
        for name in names:
            path=a.input/'runs'/name
            if sha(path)!=receipt['runs'][name]:raise ValueError('Feature cache checksum mismatch')
            seed,partition=name.removeprefix('features_').removesuffix('.npz').split('_',1)
            cache=np.load(path,allow_pickle=False)
            sources=dict(local='local_labels',balanced_local='balanced_local',self='self_labels',peer='peer_labels',balanced_self='balanced_self_labels',balanced_peer='balanced_peer_labels',balanced_mix='balanced_mix_labels')
            for client in range(6):
                public,test=cache[f'public_{client}'],cache[f'test_{client}']
                for source,key in sources.items():
                    labels=cache[f'{key}_{client}']
                    predictions=predict_readouts(public,test,labels)
                    for method,prediction in predictions.items():
                        metric=scores(cache['truth'],prediction,10)
                        rows.append(dict(seed=seed,partition=partition,client=client,source=source,method=method,**metric))
            print('Readout analysis completed:',name,flush=True)
    save_csv(out/'readouts.csv',rows,list(rows[0]))
    write(out/'completed.json',dict(manifest_sha256=sha(out/'manifest.json'),report_sha256=sha(out/'readouts.csv')))


if __name__=='__main__':main()
