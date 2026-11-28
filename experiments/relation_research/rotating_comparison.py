"""Five-method rotating-coordinator comparison. Default short; 300 needs --allow-full."""
import argparse,copy,itertools,json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.external_pilot import common
from experiments.external_pilot.prepare import read,write,sha
from experiments.mnist_cold_start.run import config,evaluation_rounds
from experiments.mnist_external_comparison.data import load_images,prepare,GraySSLModel,augment_digits
from experiments.mnist_external_comparison.run import ROOT,save_csv
from experiments.mnist_soft_teacher.run import configure_threads
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.external_controls import make,effective_config,assess
from experiments.relation_research.rotating_transport import Ledger,RotatingScores,RoutedDense,RoutedPairs,RoutedCompact
from experiments.relation_research import rotating_trainer
METHODS=('anchored_rotating','pairgraph_local_rotating','Hetero-SSFL_rotating','Hetero-SSFL_fixed','FedMKD_fixed')

def external(method,cfg,models,inputs,assessment,ledger):
 base='FedMKD' if method.startswith('FedMKD') else 'Hetero-SSFL'
 cfg=effective_config(cfg,base);wire=RoutedCompact(cfg,ledger)
 with patch.object(common,'SSLModel',GraySSLModel),patch.object(common,'augment',augment_digits):
  torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed'])
  alg=make(base,copy.deepcopy(models),cfg,wire);ev=[];rows=[]
  ev.append(dict(round=0,clients=assess(alg,inputs['private'],assessment,cfg),traffic=ledger.snapshot()))
  for rnd in range(1,cfg['rounds']+1):
   old,new=ledger.begin(rnd)
   if new!=old:
    assert base=='Hetero-SSFL'
    before=alg._target_kernel
    transferred=wire.tensor(before,old,new,f'handover:r{rnd}:kernel')
    assert before.numpy().tobytes()==transferred.numpy().tobytes()
    alg._target_kernel=transferred
   stats=alg.round(inputs['private'],inputs['public'],cfg['seed'],rnd)
   rows.append(dict(round=rnd,traffic=ledger.snapshot(),stats=stats))
   if rnd in evaluation_rounds(cfg['rounds']):ev.append(dict(round=rnd,clients=assess(alg,inputs['private'],assessment,cfg),traffic=ledger.snapshot()))
   if rnd%25==0:print(cfg['seed'],method,rnd,flush=True)
  return dict(evaluations=ev,rows=rows,traffic=ledger.snapshot(),initial=dict(encoder=common.model_digest([m.encoder for m in models])),
              final_encoder=common.model_digest([m.encoder for m in alg.models]))

def worker(task):
 seed,partition,method,data,out,rounds,period,manifest_sha,resume=task
 with threadpool_limits(1):
  cfg=dict(config(seed,False),public_encoder_lr=.1,rounds=rounds,max_bytes=120000000)
  dataset=load_images(data,False,False);models,inputs,assessment,provenance=prepare(cfg,partition,dataset)
  path=out/'runs'/f'{seed}_{partition}_{method}.json';receipt=path.with_suffix('.sha256.json')
  if resume and path.exists() and receipt.exists():
   if read(receipt)['sha256']!=sha(path):raise ValueError('Run checksum mismatch')
   run=read(path)
   if run['manifest_sha256']!=manifest_sha or run['provenance']!=provenance:raise ValueError('Run provenance mismatch')
   return run
  ledger=Ledger(period,method.endswith('_rotating'));start=time.perf_counter()
  if method.startswith(('anchored','pairgraph')):
   edges=make_matching(512,seed)
   factory=lambda *args:RotatingScores(ledger,*args)
   with patch.object(rotating_trainer,'ScoreProtocol',factory):
    run=rotating_trainer.train_arm('qflesd_1e3_peers',seed,partition,cfg,models,inputs,assessment,edges,dense_wire=RoutedDense(ledger),extra_pairs=RoutedPairs(ledger),extra_is_self=method.startswith('pairgraph'),ledger=ledger)
   assert run['traffic']['total_bytes']==ledger.snapshot()['total_bytes'],'Network ledger mismatch'
   # Conservative bound charges setup for EVERY round, and <=1024B per switch.
   bound=11510+rounds*(362320+11510+1024)
   if ledger.snapshot()['total_bytes']>=cfg['max_bytes'] or bound>=cfg['max_bytes']:raise ValueError('Method budget bound exceeded')
   run['conservative_upper_bound_bytes']=bound
  else:run=external(method,cfg,models,inputs,assessment,ledger)
  nodes=ledger.node_rows();final=[n for n in nodes if n['round']==rounds]
  run.update(config=cfg,method=method,seed=seed,partition=partition,provenance=provenance,manifest_sha256=manifest_sha,node_traffic=nodes,network_events=ledger.events,switches=ledger.switches,seconds=time.perf_counter()-start,final_encoder_sha256=run.pop('final_encoder',None),peak_node_cumulative_bytes=max(n['cumulative_total_bytes'] for n in final),peak_node_round_bytes=max(n['peak_round_total_bytes'] for n in final),migration_bytes=sum(e['bytes'] for e in ledger.events if e['kind'].startswith('migration')),control_bytes=sum(e['bytes'] for e in ledger.events if e['kind'].startswith('control')))
  write(path,run);write(receipt,dict(sha256=sha(path)));return run

def reports(out,runs):
 for seed,part in {(r['seed'],r['partition']) for r in runs}:
  same=[r for r in runs if r['seed']==seed and r['partition']==part]
  assert len({r['provenance']['inputs_sha256'] for r in same})==1
  assert len({r['initial']['encoder'] for r in same})==1
 curves=[];nodes=[];summary=[]
 for run in runs:
  context=dict(seed=run['seed'],partition=run['partition'],method=run['method'])
  nodes.extend(dict(**context,**row) for row in run['node_traffic'])
  for ev in run['evaluations']:
   enc=[c['encoder'] for c in ev['clients']]
   nt=[n for n in run['node_traffic'] if n['round']==ev['round']]
   curves.append(dict(**context,round=ev['round'],peak_node_cumulative_bytes=max(n['cumulative_total_bytes'] for n in nt),peak_node_round_bytes=max(n['peak_round_total_bytes'] for n in nt),bytes=ev['traffic']['total_bytes'],encoder_acc_pct=100*np.mean([c['acc'] for c in enc]),worst_acc_pct=100*min(c['acc'] for c in enc),nmi=np.mean([c['nmi'] for c in enc]),ari=np.mean([c['ari'] for c in enc])))
  last=curves[-1];summary.append(dict(**context,round=last['round'],acc_pct=last['encoder_acc_pct'],worst_acc_pct=last['worst_acc_pct'],bytes=last['bytes'],peak_node_cumulative_bytes=run['peak_node_cumulative_bytes'],peak_node_round_bytes=run['peak_node_round_bytes'],migration_bytes=run['migration_bytes'],control_bytes=run['control_bytes'],switches=len(run['switches']),seconds=run['seconds']))
 for name,rows in [('curves.csv',curves),('node_traffic.csv',nodes),('summary.csv',summary)]:save_csv(out/name,rows,list(rows[0]))
 pairs=[]
 for r in summary:
  for baseline in ('Hetero-SSFL_rotating','Hetero-SSFL_fixed','FedMKD_fixed'):
   other=next(x for x in summary if x['method']==baseline and x['seed']==r['seed'] and x['partition']==r['partition'])
   if r['method']==baseline:continue
   pairs.append(dict(seed=r['seed'],partition=r['partition'],method=r['method'],baseline=baseline,round=r['round'],acc_delta_pp=r['acc_pct']-other['acc_pct'],worst_delta_pp=r['worst_acc_pct']-other['worst_acc_pct'],bytes_saved_pct=100*(1-r['bytes']/other['bytes']),peak_node_saved_pct=100*(1-r['peak_node_cumulative_bytes']/other['peak_node_cumulative_bytes'])))
 save_csv(out/'paired.csv',pairs,list(pairs[0]))
 aggregate=[]
 for partition,method in sorted({(r['partition'],r['method']) for r in summary}):
  same=[r for r in summary if r['partition']==partition and r['method']==method]
  aggregate.append(dict(partition=partition,method=method,cases=len(same),mean_acc_pct=float(np.mean([r['acc_pct'] for r in same])),std_acc_pct=float(np.std([r['acc_pct'] for r in same],ddof=1)) if len(same)>1 else 0.,mean_worst_acc_pct=float(np.mean([r['worst_acc_pct'] for r in same])),mean_bytes=float(np.mean([r['bytes'] for r in same])),mean_peak_node_cumulative_bytes=float(np.mean([r['peak_node_cumulative_bytes'] for r in same])),max_peak_node_cumulative_bytes=max(r['peak_node_cumulative_bytes'] for r in same),max_peak_node_round_bytes=max(r['peak_node_round_bytes'] for r in same)))
 save_csv(out/'aggregate_summary.csv',aggregate,list(aggregate[0]))
 write(out/'completed.json',dict(runs={str(Path('runs')/f"{r['seed']}_{r['partition']}_{r['method']}.json"):sha(out/'runs'/f"{r['seed']}_{r['partition']}_{r['method']}.json") for r in runs},reports={n:sha(out/n) for n in ('curves.csv','node_traffic.csv','summary.csv','paired.csv','aggregate_summary.csv')}))

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--rounds',type=int,default=2);p.add_argument('--allow-full',action='store_true');p.add_argument('--jobs',type=int,default=4);p.add_argument('--rotation-period',type=int,default=10);p.add_argument('--seeds',default='1501,1502');p.add_argument('--partitions',default='iid,dirichlet_0.1');p.add_argument('--resume',action='store_true');a=p.parse_args()
 if not 1<=a.rounds<=(300 if a.allow_full else 100) or a.rotation_period<1 or a.jobs<1:p.error('Invalid rounds/jobs/rotation period')
 seeds=[int(s) for s in a.seeds.split(',')];parts=a.partitions.split(',')
 if any(x not in ('iid','dirichlet_0.1') for x in parts) or len(set(seeds))!=len(seeds) or len(set(parts))!=len(parts):p.error('Invalid contexts')
 out=a.output.resolve();data=a.data_dir.resolve()
 if out.is_relative_to(data) or data.is_relative_to(out):p.error('Data/output overlap')
 files=('rotating_comparison.py','rotating_transport.py','rotating_trainer.py','qflesd_ablation.py','pair_graph_teacher.py','dense_wire.py','external_controls.py')
 deps=('experiments/external_pilot/hetero.py','experiments/external_pilot/fedmkd.py','experiments/external_pilot/common.py','experiments/mnist_soft_teacher/wire.py','experiments/public_scaling/protocol.py','experiments/public_scaling/codec.py','experiments/mnist_external_comparison/wire.py','experiments/mnist_external_comparison/data.py','experiments/mnist_trainable_relations/engine.py','experiments/mnist_cold_start/run.py')
 manifest=dict(rounds=a.rounds,seeds=seeds,partitions=parts,rotation_period=a.rotation_period,data_dir=str(data),methods=METHODS,sources={f:sha(Path(__file__).parent/f) for f in files},dependencies={f:sha(ROOT/f) for f in deps},versions=dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__),notes='In-memory serialized transport; fixed-members deterministic coordinator rotation, not distributed election/failover. Hetero migrates full previous kernel. Relations reset and re-register at handover. No Self primary baseline. Endpoint totals count each network byte twice.')
 marker=out/'manifest.json'
 if marker.exists():
  if not a.resume or read(marker)!=json.loads(json.dumps(manifest)):p.error('Resume requires exact code/config')
 else:
  if out.exists() and any(out.iterdir()):p.error('Fresh empty output required')
  write(marker,manifest)
 tasks=[(s,part,m,data,out,a.rounds,a.rotation_period,sha(marker),a.resume) for s,part,m in itertools.product(seeds,parts,METHODS)]
 with ProcessPoolExecutor(max_workers=a.jobs,initializer=configure_threads) as pool:runs=list(pool.map(worker,tasks))
 reports(out,runs);print('Completed',out)

if __name__=='__main__':main()
