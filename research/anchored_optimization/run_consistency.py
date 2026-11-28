import argparse, json, os, hashlib, sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.mnist_cold_start.run import config
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.pair_graph_teacher import PairGraphTeacher
from experiments.relation_research.dense_wire import DenseWire
from experiments.relation_research.qflesd_ablation import train_arm as original
from experiments.mnist_soft_teacher.run import configure_threads
from consistency_trainer import train_arm
DATA = os.environ.get('MNIST_DATA_ROOT', '')
if not DATA or not (Path(DATA) / 'MNIST' / 'raw').is_dir():
    raise SystemExit('Set MNIST_DATA_ROOT to the parent directory containing MNIST/raw.')
p=argparse.ArgumentParser();p.add_argument('--rounds',type=int,default=2);p.add_argument('--seeds',default='1501,1502');p.add_argument('--output',required=True);a=p.parse_args()
assert 1<=a.rounds<=100
out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
configure_threads()
with threadpool_limits(1):
 data=load_images(DATA,False,False)
 for seed in map(int,a.seeds.split(',')):
  cfg=dict(config(seed,False),public_encoder_lr=.1,rounds=a.rounds,max_bytes=120000000)
  models,inputs,assessment,provenance=prepare(cfg,'dirichlet_0.1',data)
  edges=make_matching(512,seed);ref=None
  for mode,w,local in [('anchored',None,False),('compute_control',0.,False),('jsd025',.25,False),('jsd1',1.,False),('local_rank',None,True)]:
   fn=original if w is None else train_arm
   kwargs=dict(dense_wire=DenseWire(),extra_pairs=PairGraphTeacher(),extra_is_self=local)
   if w is not None:kwargs['consistency_weight']=w
   run=fn('qflesd_1e3_peers',seed,'dirichlet_0.1',cfg,models,inputs,assessment,edges,**kwargs)
   if mode=='anchored':ref=run
   if mode=='compute_control':
    assert run['evaluations']==ref['evaluations'],'Zero-weight regression mismatch'
    assert run['rows']==ref['rows'],'Schedule/wire mismatch'
   run.update(provenance=provenance,mode=mode)
   (out/f'{seed}_{mode}.json').write_text(json.dumps(run),encoding='utf-8')
   ev=run['evaluations'][-1]
   print(seed,mode,'ACC',np.mean([c['encoder']['acc'] for c in ev['clients']]),'worst',min(c['encoder']['acc'] for c in ev['clients']),'bytes',run['traffic']['total_bytes'],flush=True)