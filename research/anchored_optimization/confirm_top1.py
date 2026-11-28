import argparse,json,os,hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.mnist_cold_start.run import config
from experiments.mnist_external_comparison.data import load_images,prepare
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.qflesd_ablation import train_arm
from experiments.relation_research.dense_wire import DenseWire
from experiments.mnist_soft_teacher.run import configure_threads
from neighbor_variants import VariantPairGraphTeacher
DATA = os.environ.get('MNIST_DATA_ROOT', '')
if not DATA or not (Path(DATA) / 'MNIST' / 'raw').is_dir():
    raise SystemExit('Set MNIST_DATA_ROOT to the parent directory containing MNIST/raw.')
p=argparse.ArgumentParser();p.add_argument('--rounds',type=int,default=2);p.add_argument('--output',required=True);a=p.parse_args();assert 1<=a.rounds<=100
out=Path(a.output);out.mkdir(parents=True,exist_ok=False);configure_threads()
files=[Path(__file__),Path(__file__).with_name('neighbor_variants.py'),Path('experiments/relation_research/qflesd_ablation.py'),Path('experiments/relation_research/pair_graph_teacher.py'),Path('experiments/relation_research/dense_wire.py')]
(out/'source_manifest.json').write_text(json.dumps({str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=2),encoding='utf-8')
with threadpool_limits(1):
 data=load_images(DATA,False,False)
 for seed in [1501,1502]:
  cfg=dict(config(seed,False),public_encoder_lr=.1,rounds=a.rounds,max_bytes=120000000)
  models,inputs,assessment,provenance=prepare(cfg,'dirichlet_0.1',data)
  for variant,local in [('original',False),('top1',False),('top1',True),('lossless',False)]:
   run=train_arm('qflesd_1e3_peers',seed,'dirichlet_0.1',cfg,models,inputs,assessment,make_matching(512,seed),dense_wire=DenseWire(),extra_pairs=None if variant=='lossless' else VariantPairGraphTeacher(variant),extra_is_self=local)
   mode=variant+('_local' if local else '')
   assert run['traffic']['total_bytes'] < 108707510
   run.update(provenance=provenance,mode=mode)
   if variant=='original': reference_initial=run['initial']; reference_schedule=[x['schedule'] for x in run['rows']]
   assert run['initial']==reference_initial
   assert [x['schedule'] for x in run['rows']]==reference_schedule
   (out/f'{seed}_{mode}.json').write_text(json.dumps(run),encoding='utf-8')
   ev=run['evaluations'][-1];print(seed,mode,np.mean([c['encoder']['acc'] for c in ev['clients']]),min(c['encoder']['acc'] for c in ev['clients']),run['traffic']['total_bytes'],flush=True)