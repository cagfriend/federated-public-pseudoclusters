"""Private-support-aware relation distillation: short-only, previous methods frozen."""
import argparse
import copy
import itertools
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import read, sha, write
from experiments.mnist_cold_start.run import config as cold_config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import ROOT, save_csv
from experiments.mnist_soft_teacher.run import configure_threads, soft_codes
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching

from experiments.relation_research.validated_distill import wire_upper_bound
from experiments.relation_research.poe_distill import aggregate_teacher as raw_aggregate
TEMPERATURE = .1
ARMS=('qflesd_conf_off_self','qflesd_conf_off_peers','qflesd_support_co_self','qflesd_support_co_peers',
      'qflesd_support_all_self','qflesd_support_all_peers','qflesd_support_anchor_self','qflesd_support_anchor_peers',
      'qflesd_support_co_shuffled','qflesd_support_all_shuffled','qflesd_support_anchor_shuffled')


def support_wire_bound(cfg):
    return wire_upper_bound(cfg)+cfg['rounds']*5*(16+512)


@torch.no_grad()
def encode_private_support(client,private,public,fit):
    centers,_=fit
    z_private=client.model.encode(private).double().numpy()
    z_public=client.model.encode(public).double().numpy()
    private_distance=dense.distances(z_private,centers).min(axis=1)
    public_distance=dense.distances(z_public,centers).min(axis=1)
    radius=max(float(np.quantile(private_distance,.95)),1e-6)
    confidence=np.exp(-np.maximum(public_distance-radius,0)/radius)
    codes=np.rint(confidence*255).clip(0,255).astype(np.uint8)
    return codes,dict(private_radius95=radius,public_mean_support=float(codes.mean()/255),
                      public_fraction_zero=float(np.mean(codes==0)),public_fraction_half_supported=float(np.mean(codes>=128)))


def aggregate_supported(mode,index,cos_list,mem_list,support_list,queries,candidates,is_self=False):
    if mode=='off':return raw_aggregate('esd_self' if is_self else 'esd_peers',index,cos_list,mem_list,queries,candidates)
    contributors=[index] if is_self else [j for j in range(len(cos_list)) if j!=index]
    needed=set(contributors)|{index}
    views={}
    for j in needed:
        cosine=cos_list[j].astype(np.float64)/127.5-1
        q=mem_list[j].astype(np.float64);total=q.sum(axis=1,keepdims=True)
        q=np.divide(q,total,out=np.full_like(q,1/q.shape[1]),where=total!=0)
        co=(q[queries,None]*q[candidates]).sum(axis=2)
        support=support_list[j].astype(np.float64)/255
        pair=support[queries,None]*support[candidates]
        views[j]=(np.exp((cosine-1)/TEMPERATURE),np.exp((co-1)/TEMPERATURE),pair,support)
    def normalise(matrix,fallback):
        mass=matrix.sum(axis=1,keepdims=True)
        return np.divide(matrix,mass,out=fallback.copy(),where=mass>0)
    def combine(ids,fallback_geometry):
        a=np.mean([views[j][0]*(views[j][2] if mode in ('all','anchor') else 1) for j in ids],axis=0)
        b=np.mean([views[j][1]*views[j][2] for j in ids],axis=0)
        pcos=normalise(a,fallback_geometry)
        pco=normalise(b,pcos)
        return .5*pcos+.5*pco
    own_raw_geometry=views[index][0]/views[index][0].sum(axis=1,keepdims=True)
    own=combine([index],own_raw_geometry)
    if is_self:return own
    raw_geometry=np.mean([views[j][0] for j in contributors],axis=0)
    raw_geometry/=raw_geometry.sum(axis=1,keepdims=True)
    peer=combine(contributors,own_raw_geometry if mode in ('all','anchor') else raw_geometry)
    peer_mass=np.sum([views[j][3][queries] for j in contributors],axis=0)
    if mode in ('all','anchor'):
        missing=peer_mass==0
        peer[missing]=own[missing]
    if mode=='anchor':
        own_mass=views[index][3][queries]
        alpha=np.divide(own_mass,own_mass+peer_mass,out=np.ones_like(own_mass),where=(own_mass+peer_mass)>0)
        peer=alpha[:,None]*own+(1-alpha[:,None])*peer
    if not np.isfinite(peer).all() or np.any(peer<0) or not np.allclose(peer.sum(axis=1),1,atol=1e-12,rtol=0):raise ValueError('Invalid supported teacher')
    return peer


def train_arm(arm, seed, partition, cfg, models, inputs, assessment, edges):
    """arm is one of:
       local_only
       baseline_peers
       qflesd_1e3_self, qflesd_1e3_peers, qflesd_1e3_shuffled
       qflesd_3e3_self, qflesd_3e3_peers
    """
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))

    mode='off' if '_conf_off_' in arm else ('co' if '_support_co_' in arm else ('anchor' if '_support_anchor_' in arm else 'all'))
    support_records=[]
    is_local_only = (arm == 'local_only')
    is_baseline = (arm == 'baseline_peers')
    is_self = arm.endswith('_self')
    is_shuffled = arm.endswith('_shuffled')
    communicates = (not is_local_only) and (not is_self)

    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4) if communicates else None
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

    pub_adam = None
    mom_enc = None
    if arm.startswith('qflesd_'):
        pub_lr = 0.003 if '3e3' in arm else 0.001
        pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=pub_lr) for c in clients]
        mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]

    def traffic():
        base = traffic_snapshot(protocol)
        return dict(up_bytes=base['up_bytes'] + up, down_bytes=base['down_bytes'] + down,
                    total_bytes=base['total_bytes'] + up + down, dense_up_bytes=up, dense_down_bytes=down)

    def evaluate(rnd):
        evaluations.append(dict(round=rnd,
                                clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
                                traffic=traffic()))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'],
                                        np.random.SeedSequence([seed, 1610, c.index, rnd])))

        orders = []
        if not is_local_only:
            codes = []
            for c, x in zip(clients, private, strict=True):
                fits[c.index], code = soft_codes(c, x, public, edges,
                                                 None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
                codes.append(code)
            support_arrays=[]
            for i,(c,x) in enumerate(zip(clients,private,strict=True)):
                support,detail=encode_private_support(c,x,public,fits[i])
                if i and communicates:
                    support,extra=dense.serialize_array(support,rnd,i,4)
                    up+=extra
                support_arrays.append(support)
                support_records.append(dict(round=rnd,client=i,**detail))
            if protocol is not None:
                protocol.exchange(codes)
                targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
            else:
                # Pure self control: own 4-bit soft co-clustering codes, 0 bytes
                targets = [x.astype(np.float64) / 15.0 for x in codes]

            queries, candidates = dense.graph(seed, rnd, len(public))
            teacher_scores = []
            cosine_arrays=[];membership_arrays=[]
            for i, c in enumerate(clients):
                cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
                if i and communicates:
                    cosine, n = dense.serialize_array(cosine, rnd, i, 1)
                    membership, m = dense.serialize_array(membership, rnd, i, 2)
                    up += n + m
                cosine_arrays.append(cosine);membership_arrays.append(membership)
                if is_baseline:
                    teacher_scores.append(dense.teacher_from_wire(cosine, membership, queries, candidates))
                else:
                    cos_f = cosine.astype(np.float64) / 127.5 - 1.0
                    mem_f = membership.astype(np.float64)
                    tot = mem_f.sum(axis=1, keepdims=True)
                    mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
                    co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
                    teacher_scores.append((np.exp((cos_f - 1.0) / TEMPERATURE), np.exp((co_f - 1.0) / TEMPERATURE)))

            teachers = []
            for i in range(len(clients)):
                chosen=aggregate_supported(mode,i,cosine_arrays,membership_arrays,support_arrays,queries,candidates,is_self)
                code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255).astype(np.uint8)
                if i and communicates:
                    code, n = dense.serialize_array(code, rnd, i, 3)
                    down += n
                decoded = code.astype(np.float64)
                dist = decoded / decoded.sum(axis=1, keepdims=True)
                if is_shuffled:
                    rng_s = np.random.default_rng(np.random.SeedSequence([seed, 8801, rnd, i]))
                    # Permute query-to-teacher correspondence AND 4-bit edge targets
                    dist = dist[rng_s.permutation(len(dist))]
                    targets[i] = targets[i][rng_s.permutation(len(targets[i]))]
                teachers.append(torch.tensor(dist, dtype=torch.float32))

            for c, values, teacher in zip(clients, targets, teachers, strict=True):
                order = selected_edges(spec, seed, c.index, rnd)
                orders.append(order)
                if is_baseline:
                    for step, ids in enumerate(order.reshape(-1, cfg['relation_batch'])):
                        qrows = np.array_split(np.arange(len(queries)), cfg['public_steps'])[step]
                        vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                        left, right = inverse.reshape(-1, 2).T
                        c.public_optimizer.zero_grad(set_to_none=True)
                        features = c.model.encode(public[vertices])
                        similarity = (features[left] * features[right]).sum(dim=1)
                        target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                        loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                        all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                        z = c.model.encode(public[all_ids])
                        qindex = np.searchsorted(all_ids, queries[qrows])
                        cindex = np.searchsorted(all_ids, candidates[qrows])
                        logits = (z[qindex, None] * z[cindex]).sum(dim=2) / TEMPERATURE
                        loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                        loss.backward()
                        c.public_optimizer.step()
                else:
                    opt = pub_adam[c.index]
                    q_splits = np.array_split(np.arange(len(queries)), 4)
                    for step in range(4):
                        qrows = q_splits[step]
                        ids = order.reshape(-1, cfg['relation_batch'])[step % cfg['public_steps']]
                        vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                        left, right = inverse.reshape(-1, 2).T
                        opt.zero_grad(set_to_none=True)
                        features = c.model.encode(public[vertices])
                        similarity = (features[left] * features[right]).sum(dim=1)
                        target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                        loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                        all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                        z = c.model.encode(public[all_ids])
                        qindex = np.searchsorted(all_ids, queries[qrows])
                        cindex = np.searchsorted(all_ids, candidates[qrows])
                        with torch.no_grad():
                            for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                                p_m.mul_(0.99).add_(p_s, alpha=0.01)
                            z_k = mom_enc[c.index](public[all_ids])
                        logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                        loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                        loss.backward()
                        opt.step()

        if traffic()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {traffic()['total_bytes']}")
        rows.append(dict(round=rnd, schedule=schedule_digest(orders) if orders else None, traffic=traffic()))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {partition} {arm} {rnd}/{cfg['rounds']}", flush=True)
    return dict(case=dict(seed=seed, partition=partition, arm=arm), initial=initial,
                rows=rows, evaluations=evaluations, traffic=traffic(),support_records=support_records,support_mode=mode)


def run_case(args):
    seed,part,data,out,rounds,arms,manifest_hash,resume=args
    with threadpool_limits(1):
        dataset=load_images(data,False,False)
        cfg=dict(cold_config(seed,False),public_encoder_lr=.1,rounds=rounds,max_bytes=120000000)
        models,inputs,assessment,provenance=prepare(cfg,part,dataset)
        edges=make_matching(512,seed)
        rows=[];receipts={};signature=None
        for arm in arms:
            path=out/'runs'/f'{seed}_{part}_{arm}.json';receipt_path=path.with_suffix('.sha256.json')
            if resume and path.exists() and receipt_path.exists():
                receipt=read(receipt_path)
                if receipt['sha256']!=sha(path):raise ValueError('Checksum mismatch')
                run=read(path)
                if run['manifest_sha256']!=manifest_hash or run['provenance']!=provenance:raise ValueError('Provenance mismatch')
            else:
                start=time.perf_counter();run=train_arm(arm,seed,part,cfg,models,inputs,assessment,edges)
                run.update(provenance=provenance,manifest_sha256=manifest_hash,elapsed_seconds=time.perf_counter()-start)
                write(path,run);write(receipt_path,dict(sha256=sha(path)))
            sig=(run['initial'],[r['schedule'] for r in run['rows']])
            if signature is None:signature=sig
            elif sig!=signature:raise ValueError('Initial/sampling mismatch')
            actual=run['traffic']['total_bytes']
            if arm.endswith('_self'):
                if actual!=0:raise ValueError('Self communicated')
            elif actual>=120000000 or actual>support_wire_bound(cfg):raise ValueError('Budget violated')
            receipts[path.name]=sha(path)
            for point in run['evaluations']:
                row=dict(seed=seed,partition=part,arm=arm,round=point['round'],bytes=point['traffic']['total_bytes'])
                for metric in ('encoder','native'):
                    for field in ('acc','nmi','ari','largest'):row[f'{metric}_{field}']=float(np.mean([c[metric][field] for c in point['clients']]))
                    row[f'{metric}_worst']=min(c[metric]['acc'] for c in point['clients'])
                    row[f'{metric}_max_largest']=max(c[metric]['largest'] for c in point['clients'])
                rows.append(row)
        return rows,receipts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=50);p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--seeds',default='1501,1502');p.add_argument('--partitions',default='iid,dirichlet_0.1')
    p.add_argument('--arms',default='qflesd_conf_off_self,qflesd_conf_off_peers,qflesd_support_co_self,qflesd_support_co_peers,qflesd_support_all_self,qflesd_support_all_peers,qflesd_support_anchor_self,qflesd_support_anchor_peers')
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 1<=a.rounds<=100 or a.jobs<1:p.error('Short only: 1..100 rounds')
    arms=a.arms.split(',');seeds=[int(s) for s in a.seeds.split(',')];parts=a.partitions.split(',')
    if len(set(arms))!=len(arms) or any(x not in ARMS for x in arms):p.error('Unknown/duplicate arm')
    if len(set(seeds))!=len(seeds) or len(set(parts))!=len(parts) or any(x not in ('iid','dirichlet_0.1') for x in parts):p.error('Invalid contexts')
    out,data=a.output.resolve(),a.data_dir.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out):p.error('Paths overlap')
    options={k:v for k,v in vars(a).items() if k!='resume'};options.update(output=str(out),data_dir=str(data))
    manifest=dict(options=options,source_sha256=sha(Path(__file__)),old_trainer_sha256=sha(ROOT/'experiments/relation_research/qflesd_ablation.py'),
                  configs={str(s):dict(cold_config(s,False),public_encoder_lr=.1,rounds=a.rounds,max_bytes=120000000) for s in seeds},
                  full_300_wire_upper_bound=95627510,
                  dependencies={name:sha(ROOT/name) for name in ('experiments/mnist_trainable_relations/engine.py','experiments/mnist_dense_teacher/run.py','experiments/mnist_soft_teacher/run.py','experiments/mnist_soft_teacher/wire.py','experiments/public_scaling/codec.py','experiments/public_scaling/protocol.py','experiments/mnist_external_comparison/data.py','experiments/mnist_cold_start/run.py')},
                  versions=dict(torch=str(torch.__version__),numpy=np.__version__),
                  note='No full run. Feature-distance private support heuristic is uploaded as 512 uint8 scores per client per round, counted including 16B header. Extra 792000B over 300 rounds. Fixed4bit channel unchanged; confidence-off has same packets but identical old model trajectory. No raw private images/centers uploaded. Assessment remains private-fit KMeans. Confidence is not labelled correctness.')
    marker=out/'manifest.json'
    if marker.exists():
        if not a.resume or read(marker)!=manifest:p.error('Resume needs matching config/code/data')
    else:
        if out.exists() and any(out.iterdir()):p.error('Fresh empty output required')
        write(marker,manifest)
    cases=[(s,part,data,out,a.rounds,arms,sha(marker),a.resume) for s,part in itertools.product(seeds,parts)]
    with ProcessPoolExecutor(max_workers=min(a.jobs,len(cases)),initializer=configure_threads) as pool:results=list(pool.map(run_case,cases))
    rows=[];receipts={}
    for rr,hh in results:rows+=rr;receipts.update(hh)
    save_csv(out/'curves.csv',rows,list(rows[0]));write(out/'completed.json',dict(manifest_sha256=sha(marker),runs=receipts,report_sha256=sha(out/'curves.csv')))
    print('Completed coverage-aware short study',out,flush=True)


if __name__=='__main__':main()