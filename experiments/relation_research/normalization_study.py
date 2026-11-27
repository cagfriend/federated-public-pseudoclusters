"""Short-only exponent-scale calibration study; original ESD remains unchanged.
Only teacher aggregation changes. Self/raw ESD delegate to frozen original functions.
No access to true labels in aggregation or heuristic weights. Diagnostics use received bytes.
"""
import argparse
import itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.relation_research import poe_distill as base
from experiments.external_pilot.prepare import read,write,sha
from experiments.mnist_external_comparison.data import load_images,prepare
from experiments.mnist_external_comparison.run import ROOT,save_csv
from experiments.mnist_cold_start.run import config
from experiments.mnist_soft_teacher.run import configure_threads
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.validated_distill import wire_upper_bound

_RAW=base.aggregate_teacher
SETTINGS={
    'esd_self':(0.,False),'esd_peers':(0.,False),
    'normexp_peers':(1.,True),'normexp_shuffled':(1.,True),
    'norm_only_peers':(1.,False),'weight_only_peers':(0.,True),
    'half_norm_peers':(.5,True),'quarter_norm_peers':(.25,True),
}


def aggregate_with_details(arm,idx,cos_list,mem_list,queries,candidates,details=False):
    beta,weighted=SETTINGS[arm]
    contributors=[idx] if arm.endswith('_self') else [j for j in range(len(cos_list)) if j!=idx]
    cos_e=[];co_e=[];prior=[];entropy=[];spread=[]
    for j in contributors:
        cosine=cos_list[j].astype(np.float64)/127.5-1
        membership=mem_list[j].astype(np.float64)
        total=membership.sum(axis=1,keepdims=True)
        membership=np.divide(membership,total,out=np.full_like(membership,1/membership.shape[1]),where=total!=0)
        co=(membership[queries,None]*membership[candidates]).sum(axis=2)
        cos_e.append(np.exp((cosine-1)/base.TEMPERATURE));co_e.append(np.exp((co-1)/base.TEMPERATURE))
        prior.append(base.client_reliability(cosine,membership) if weighted else 1.)
        occupancy=membership.mean(axis=0).clip(1e-12);occupancy/=occupancy.sum()
        entropy.append(float(-(occupancy*np.log(occupancy)).sum()/np.log(len(occupancy))))
        spread.append(float(cosine.std()))
    prior=np.asarray(prior);prior/=prior.sum()
    z_cos=np.asarray([a.sum(axis=1).mean() for a in cos_e]);z_co=np.asarray([a.sum(axis=1).mean() for a in co_e])
    def divisor(z):
        if beta==1:return z
        if beta==0:return 1.
        if beta==.5:return np.sqrt(z)
        return z**beta
    scaled_cos=[w*e/divisor(z) for w,e,z in zip(prior,cos_e,z_cos,strict=True)]
    scaled_co=[w*e/divisor(z) for w,e,z in zip(prior,co_e,z_co,strict=True)]
    a=sum(scaled_cos);b=sum(scaled_co)
    if arm in ('esd_self','esd_peers'):
        teacher=_RAW(arm,idx,cos_list,mem_list,queries,candidates)
    else:teacher=.5*a/a.sum(axis=1,keepdims=True)+.5*b/b.sum(axis=1,keepdims=True)
    if not np.isfinite(teacher).all() or np.any(teacher<0) or not np.allclose(teacher.sum(axis=1),1,atol=1e-12,rtol=0):
        raise ValueError('Invalid teacher distribution')
    meta=None
    if details:
        cos_mass=np.stack([e.sum(axis=1) for e in scaled_cos]);co_mass=np.stack([e.sum(axis=1) for e in scaled_co])
        meta=dict(student=idx,contributors=contributors,beta=beta,weighted=weighted,heuristic_prior=prior.tolist(),
                  cosine_spread=spread,membership_marginal_entropy=entropy,
                  mean_exp_cos_row_mass=z_cos.tolist(),mean_exp_co_row_mass=z_co.tolist(),
                  mean_query_cos_share=(cos_mass/cos_mass.sum(axis=0)).mean(axis=1).tolist(),
                  mean_query_co_share=(co_mass/co_mass.sum(axis=0)).mean(axis=1).tolist(),
                  pre_downlink_teacher_entropy=float(-(teacher*np.log(teacher.clip(1e-12))).sum(axis=1).mean()))
    return teacher,meta


def worker(args):
    seed,part,data,out,rounds,arms,manifest_hash,resume=args
    cfg=dict(config(seed,False),public_encoder_lr=.1,rounds=rounds,max_bytes=120000000)
    rows=[];receipts={};diag_hashes={};signature=None
    with threadpool_limits(1):
        dataset=load_images(data,False,False)
        models,inputs,assessment,provenance=prepare(cfg,part,dataset)
        edges=make_matching(512,seed)
        for arm in arms:
            name=f'{seed}_{part}_{arm}.json';path=out/'runs'/name;diag_path=out/'diagnostics'/name;receipt_path=path.with_suffix('.sha256.json')
            if resume and path.exists() and diag_path.exists() and receipt_path.exists():
                old=read(receipt_path)
                if sha(path)!=old['sha256'] or sha(diag_path)!=old['diagnostics_sha256']:raise ValueError('Resume checksum mismatch')
                run=read(path)
                if run['manifest_sha256']!=manifest_hash or run['provenance']!=provenance:raise ValueError('Resume provenance mismatch')
            else:
                diagnostics=[];calls=[0]
                saved=base.aggregate_teacher
                def wrapped(name,i,cos,mem,queries,candidates):
                    rnd=calls[0]//6+1;calls[0]+=1
                    capture=rnd in (1,10,20,50,rounds)
                    teacher,detail=aggregate_with_details(name,i,cos,mem,queries,candidates,capture)
                    if detail is not None:diagnostics.append(dict(round=rnd,**detail))
                    return teacher
                base.aggregate_teacher=wrapped
                start=time.perf_counter()
                try:run=base.train_arm(arm,seed,part,cfg,models,inputs,assessment,edges)
                finally:base.aggregate_teacher=saved
                if calls[0]!=6*rounds:raise ValueError('Unexpected teacher call schedule')
                run.update(provenance=provenance,manifest_sha256=manifest_hash,config=cfg,aggregation_settings=SETTINGS[arm],elapsed_seconds=time.perf_counter()-start)
                write(diag_path,dict(note='Actual training teacher inputs; shares averaged per query, not ratios of global row sums. Before downlink quantisation.',records=diagnostics))
                write(path,run);write(receipt_path,dict(sha256=sha(path),diagnostics_sha256=sha(diag_path)))
            current=(run['initial'],[r['schedule'] for r in run['rows']])
            if signature is None:signature=current
            elif signature!=current:raise ValueError('Initial states/edge selection not paired')
            actual=run['traffic']['total_bytes']
            if arm.endswith('_self'):
                if actual!=0:raise ValueError('Self control communicated')
            elif actual>wire_upper_bound(cfg) or actual>=cfg['max_bytes']:raise ValueError('Wire upper bound failed')
            receipts[name]=sha(path);diag_hashes[name]=sha(diag_path)
            for point in run['evaluations']:
                row=dict(seed=seed,partition=part,arm=arm,round=point['round'],bytes=point['traffic']['total_bytes'])
                for metric in ('encoder','native'):
                    for field in ('acc','nmi','ari','largest'):row[f'{metric}_{field}']=float(np.mean([c[metric][field] for c in point['clients']]))
                    row[f'{metric}_worst']=min(c[metric]['acc'] for c in point['clients'])
                    row[f'{metric}_max_largest']=max(c[metric]['largest'] for c in point['clients'])
                rows.append(row)
    return rows,receipts,diag_hashes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=100);p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--seeds',default='1507,1508');p.add_argument('--partitions',default='iid,dirichlet_0.1')
    p.add_argument('--arms',default='esd_self,esd_peers,normexp_peers,normexp_shuffled');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if not 1<=a.rounds<=100 or a.jobs<1:p.error('Short study only: 1..100 rounds')
    seeds=[int(s) for s in a.seeds.split(',')];parts=a.partitions.split(',');arms=a.arms.split(',')
    if len(set(arms))!=len(arms) or any(x not in SETTINGS for x in arms):p.error('Unknown or duplicate arm')
    if any(x not in ('iid','dirichlet_0.1') for x in parts) or len(set(parts))!=len(parts) or len(set(seeds))!=len(seeds):p.error('Invalid/duplicate contexts')
    data,out=a.data_dir.resolve(),a.output.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out):p.error('Output overlaps data')
    options={k:v for k,v in vars(a).items() if k!='resume'};options.update(data_dir=str(data),output=str(out))
    manifest=dict(options=options,settings={name:list(SETTINGS[name]) for name in arms},source_sha256=sha(Path(__file__)),base_sha256=sha(Path(base.__file__)),
                  configs={str(s):dict(config(s,False),public_encoder_lr=.1,rounds=a.rounds,max_bytes=120000000) for s in seeds},
                  full_300_upper_bytes=94835510,versions=dict(torch=str(torch.__version__),numpy=np.__version__),
                  dependencies={name:sha(ROOT/name) for name in ('experiments/mnist_trainable_relations/engine.py','experiments/mnist_dense_teacher/run.py','experiments/mnist_soft_teacher/run.py','experiments/mnist_soft_teacher/wire.py','experiments/public_scaling/codec.py','experiments/public_scaling/protocol.py','experiments/mnist_external_comparison/data.py','experiments/mnist_cold_start/run.py')},
                  notes='No 300-round run. No labelled quality weighting. Original ESD/self preserved; candidate changes dense aggregation only. Main 4bit channel unchanged.')
    marker=out/'manifest.json'
    if marker.exists():
        if not a.resume or read(marker)!=manifest:p.error('Resume needs matching code/config/data/environment')
    else:
        if out.exists() and any(out.iterdir()):p.error('Use a new empty output')
        write(marker,manifest)
    args=[(s,part,data,out,a.rounds,arms,sha(marker),a.resume) for s,part in itertools.product(seeds,parts)]
    with ProcessPoolExecutor(max_workers=min(a.jobs,len(args)),initializer=configure_threads) as pool:results=list(pool.map(worker,args))
    rows=[];receipts={};diag={}
    for rr,hh,dd in results:rows+=rr;receipts.update(hh);diag.update(dd)
    save_csv(out/'curves.csv',rows,list(rows[0]));write(out/'completed.json',dict(manifest_sha256=sha(marker),runs=receipts,diagnostics=diag,report_sha256=sha(out/'curves.csv')))
    print('Completed normalisation short study',out,flush=True)


if __name__=='__main__':main()
