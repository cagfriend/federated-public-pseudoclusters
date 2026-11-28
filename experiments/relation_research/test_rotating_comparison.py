import copy
import numpy as np
import torch
from unittest.mock import patch
from experiments.mnist_cold_start.run import config
from experiments.mnist_external_comparison.data import load_images,prepare
from experiments.mnist_soft_teacher.run import configure_threads
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.rotating_transport import Ledger,RotatingScores,RoutedDense,RoutedPairs
from experiments.relation_research.rotating_comparison import external
from experiments.relation_research import rotating_trainer,qflesd_ablation
from experiments.relation_research.dense_wire import DenseWire
from experiments.relation_research.pair_graph_teacher import PairGraphTeacher
from threadpoolctl import threadpool_limits
DATA='C:/Users/tjp/Documents/Codex/2026-10-14/new-chat/outputs/federated-public-pseudoclusters/outputs/mnist_external_comparison/data'

def test_integer_aggregate_survives_all_six_leaders():
 ledger=Ledger(1,True);cfg=config(1502,False);edges=make_matching(512,1502)
 p=RotatingScores(ledger,edges,512,10,cfg['widths'],4);r=np.random.default_rng(7)
 for rnd in range(1,7):
  ledger.begin(rnd);scores=[r.integers(0,16,256,dtype=np.uint8) for _ in range(6)];p.exchange(scores)
  expected=np.sum(scores,axis=0)
  for c in p.client_counts:np.testing.assert_array_equal(c,expected)
 assert len(ledger.switches)==5
 rows=ledger.node_rows();final=rows[-6:]
 assert sum(x['cumulative_total_bytes'] for x in final)==2*ledger.snapshot()['total_bytes']

def test_rotation_matches_fixed_training():
 torch.set_num_threads(1)
 with threadpool_limits(1):
  cfg=dict(config(1502,False),public_encoder_lr=.1,rounds=6,max_bytes=120000000)
  models,inputs,assessment,_=prepare(cfg,'dirichlet_0.1',load_images(DATA,False,False));edges=make_matching(512,1502)
  for local in (False,True):
   gold=qflesd_ablation.train_arm('qflesd_1e3_peers',1502,'dirichlet_0.1',cfg,models,inputs,assessment,edges,dense_wire=DenseWire(),extra_pairs=PairGraphTeacher(),extra_is_self=local)
   ledger=Ledger(1,True)
   with patch.object(rotating_trainer,'ScoreProtocol',lambda *args:RotatingScores(ledger,*args)):
    run=rotating_trainer.train_arm('qflesd_1e3_peers',1502,'dirichlet_0.1',cfg,models,inputs,assessment,edges,dense_wire=RoutedDense(ledger),extra_pairs=RoutedPairs(ledger),extra_is_self=local,ledger=ledger)
   assert run['initial']==gold['initial']
   assert [x['clients'] for x in run['evaluations']]==[x['clients'] for x in gold['evaluations']]
   assert [x['schedule'] for x in run['rows']]==[x['schedule'] for x in gold['rows']]
   assert run['traffic']['total_bytes']==ledger.snapshot()['total_bytes']
   ledger.node_rows()
  fixed=external('Hetero-SSFL_fixed',cfg,models,inputs,assessment,Ledger(1,False))
  ledger=Ledger(1,True);rotated=external('Hetero-SSFL_rotating',cfg,models,inputs,assessment,ledger)
  assert [e['clients'] for e in fixed['evaluations']]==[e['clients'] for e in rotated['evaluations']]
  assert [x['stats'] for x in fixed['rows']]==[x['stats'] for x in rotated['rows']]
  assert sum(e['bytes'] for e in ledger.events if e['kind'].startswith('migration'))>5*512*512*4
