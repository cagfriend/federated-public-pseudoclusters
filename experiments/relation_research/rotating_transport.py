"""Physical-node ledgers and deterministic coordinator rotation; in-memory transport."""
import copy,json


from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.public_scaling.protocol import Traffic
from experiments.mnist_external_comparison.wire import CompactWire
from experiments.relation_research.dense_wire import encode_packet,decode_packet
from experiments.relation_research.pair_graph_teacher import PairGraphTeacher

# Fixed small receipt ACK charged per notified client at handover.
CONTROL_ACK_BYTES=8

class Ledger:
 def __init__(self,period=10,rotating=True):
  self.period=period; self.rotating=rotating; self.round=0; self.leader=0; self.events=[]; self.switches=[]
 def begin(self,rnd):
  new=((rnd-1)//self.period)%6 if self.rotating and rnd>0 else 0
  old=self.leader; self.round=rnd
  if new!=old:
   packet=json.dumps(dict(kind='coordinator_schedule',round=rnd,old=old,new=new,period=self.period),separators=(',',':')).encode()
   decoded=json.loads(packet); assert decoded['new']==new
   # Deterministic schedule is pre-agreed; still account a switch notification and receipt ACKs.
   for c in range(6):
    if c!=new:
     self.add(len(packet)+4,new,c,'control_down'); self.add(CONTROL_ACK_BYTES,c,new,'control_up')
   self.switches.append(dict(round=rnd,old=old,new=new))
  self.leader=new
  return old,new
 def add(self,n,src,dst,kind):
  if src==dst:return
  self.events.append(dict(round=self.round,source=int(src),destination=int(dst),bytes=int(n),kind=kind))
 def snapshot(self,kinds=None):
  ev=[e for e in self.events if kinds is None or e['kind'] in kinds]
  total=sum(e['bytes'] for e in ev)
  up=sum(e['bytes'] for e in ev if e['kind'].endswith('_up'))
  # up/down here describe logical packet classes, not a fixed destination ID.
  return dict(total_bytes=total,up_bytes=up,down_bytes=total-up,messages=len(ev))
 def node_rows(self):
  tx=np.zeros(6,dtype=np.int64); rx=tx.copy(); rows=[]
  rounds=sorted(set([0]+[e['round'] for e in self.events]))
  peak=np.zeros(6,dtype=np.int64)
  for rnd in rounds:
   rt=np.zeros(6,dtype=np.int64); rr=rt.copy()
   for e in self.events:
    if e['round']==rnd:rt[e['source']]+=e['bytes'];rr[e['destination']]+=e['bytes']
   tx+=rt;rx+=rr;peak=np.maximum(peak,rt+rr)
   leader=((rnd-1)//self.period)%6 if self.rotating and rnd>0 else 0
   for c in range(6):rows.append(dict(round=rnd,client=c,aggregator=leader,round_tx_bytes=int(rt[c]),round_rx_bytes=int(rr[c]),round_total_bytes=int(rt[c]+rr[c]),cumulative_tx_bytes=int(tx[c]),cumulative_rx_bytes=int(rx[c]),cumulative_total_bytes=int(tx[c]+rx[c]),peak_round_total_bytes=int(peak[c])))
  assert int((tx+rx).sum())==2*self.snapshot()['total_bytes']
  return rows

class RotatingScores:
 def __init__(self,ledger,edges,samples,classes,widths,bits):
  self.ledger=ledger;self.args=(edges,samples,classes,widths,bits);self.active=None;self.owner=None
  self.traffic=SimpleNamespace(snapshot=lambda:ledger.snapshot({'fixed_up','fixed_down','control_up','control_down'}))
  self.reset()
 def reset(self):
  # A new coordinator re-registers the fixed graph and metadata and rebuilds the
  # full 4-bit baseline. This is deliberately conservative: it charges setup again
  # instead of assuming the previous differential state may be reused for free.
  leader=self.ledger.leader;self.mapping=[leader]+[c for c in range(6) if c!=leader]
  edges,samples,classes,widths,bits=self.args
  original_add=Traffic.add;ledger=self.ledger;mapping=self.mapping
  def add(obj,packet,source,destination):
   original_add(obj,packet,source,destination)
   ledger.add(len(packet),mapping[source],mapping[destination],'fixed_up' if destination==0 else 'fixed_down')
  with patch.object(Traffic,'add',add):
   self.active=ScoreProtocol(edges,samples,classes,tuple(widths[c] for c in mapping),bits)
  self.owner=leader;self.sum_maximum=self.active.sum_maximum
 def exchange(self,scores):
  if self.owner!=self.ledger.leader:self.reset()
  original_add=Traffic.add;ledger=self.ledger;mapping=self.mapping
  def add(obj,packet,source,destination):
   original_add(obj,packet,source,destination)
   ledger.add(len(packet),mapping[source],mapping[destination],'fixed_up' if destination==0 else 'fixed_down')
  with patch.object(Traffic,'add',add):self.active.exchange([scores[c] for c in mapping])
  self.client_counts=[None]*6
  for virtual,physical in enumerate(mapping):self.client_counts[physical]=self.active.client_counts[virtual]

class RoutedDense:
 def __init__(self,ledger):self.ledger=ledger
 def __call__(self,array,rnd,client,kind):
  packet=encode_packet(array,rnd,client,kind)
  result=decode_packet(packet,array.shape,rnd,client,kind)
  src,dst=(client,self.ledger.leader) if kind in (1,2) else (self.ledger.leader,client)
  self.ledger.add(len(packet),src,dst,'dense_up' if kind in (1,2) else 'dense_down')
  return result,len(packet)

class RoutedPairs(PairGraphTeacher):
 def __init__(self,ledger):super().__init__();self.ledger=ledger
 def exchange_indices(self,indices,rnd,client,kind,transmit):
  result,n=super().exchange_indices(indices,rnd,client,kind,transmit)
  if n:
   src,dst=(client,self.ledger.leader) if kind==8 else (self.ledger.leader,client)
   self.ledger.add(n,src,dst,'pairs_up' if kind==8 else 'pairs_down')
  return result,n

class RoutedCompact(CompactWire):
 def __init__(self,cfg,ledger):super().__init__(cfg);self.ledger=ledger
 def _roundtrip(self,value,src,dst,tag):
  # Existing algorithms address logical coordinator 0. Client IDs never change.
  if tag.endswith(':repr') or tag.endswith('/online'):actual_src,actual_dst=src,self.ledger.leader
  elif tag.endswith(':target') or tag.startswith('fedmkd/aligned-client-'):actual_src,actual_dst=self.ledger.leader,dst
  elif tag.startswith('handover:'):actual_src,actual_dst=src,dst
  else:raise ValueError('Unrecognized transfer: '+tag)
  before=self.total
  result=super()._roundtrip(value,actual_src,actual_dst,tag)
  n=self.total-before
  if n:self.ledger.add(n,actual_src,actual_dst,'migration_up' if tag.startswith('handover:') else ('external_up' if actual_dst==self.ledger.leader else 'external_down'))
  return result