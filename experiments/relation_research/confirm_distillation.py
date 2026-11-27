"""Short-only independent-seed confirmation of original and mixed relation distillation.
The two families retain their own exact pure-self controls. No 300-round execution.
"""
import argparse
import itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import numpy as np
from experiments.external_pilot.prepare import write,read,sha
from experiments.mnist_external_comparison.run import ROOT,save_csv
from experiments.mnist_cold_start.run import config
from experiments.mnist_soft_teacher.run import configure_threads
from experiments.relation_research import qflesd_ablation as original
from experiments.relation_research import qflesd_refine as mixed


def worker(args):
    seed,partition,data,out,rounds,manifest_hash=args
    old_arms=['local_only','baseline_peers','qflesd_1e3_self','qflesd_1e3_peers']
    new_arms=['softw_self','mix_4s_peers','mix_4s_shuffled']
    rr,hh=original.run_case((seed,partition,data,out,rounds,old_arms,manifest_hash))
    mm,nn=mixed.run_case((seed,partition,data,out,rounds,new_arms,manifest_hash))
    initial=read(out/'runs'/f'{seed}_{partition}_{old_arms[0]}.json')['initial']
    for name in list(hh)+list(nn):
        if read(out/'runs'/name)['initial'] != initial:
            raise ValueError('Cross-family initial state mismatch')
    return rr+mm,hh|nn


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=60)
    p.add_argument('--seeds',default='1505,1506')
    p.add_argument('--partitions',default='dirichlet_0.1')
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    if not 1<=a.rounds<=100 or a.jobs<1:p.error('Short-only: 1..100 rounds')
    data,out=a.data_dir.resolve(),a.output.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out) or (out.exists() and any(out.iterdir())):p.error('New empty output separate from data required')
    seeds=[int(s) for s in a.seeds.split(',')];parts=a.partitions.split(',')
    if any(v not in ('iid','dirichlet_0.1') for v in parts):p.error('Unknown partition')
    manifest=dict(options=vars(a)|dict(output=str(out),data_dir=str(data)),source_sha256=sha(Path(__file__)),
                  dependencies={str(Path(m.__file__).relative_to(ROOT)):sha(Path(m.__file__)) for m in [original,mixed]},
                  configs={str(s):dict(config(s,False),public_encoder_lr=.1,rounds=a.rounds,max_bytes=120000000) for s in seeds},
                  full_300_wire_upper_bound=94835510,
                  note='Both families frozen before independent seeds. Pure-self has zero bytes. Shuffled destroys both teacher-row and fixed-edge target correspondence.')
    write(out/'manifest.json',manifest)
    cases=[(s,v,data,out,a.rounds,sha(out/'manifest.json')) for s,v in itertools.product(seeds,parts)]
    with ProcessPoolExecutor(max_workers=min(a.jobs,len(cases)),initializer=configure_threads) as pool:
        results=list(pool.map(worker,cases))
    rows=[];receipts={}
    for rr,hh in results:rows+=rr;receipts.update(hh)
    save_csv(out/'curves.csv',rows,list(rows[0]))
    write(out/'completed.json',dict(manifest_sha256=sha(out/'manifest.json'),runs=receipts,report_sha256=sha(out/'curves.csv')))
    print('Completed independent short confirmation',out,flush=True)


if __name__=='__main__':main()
