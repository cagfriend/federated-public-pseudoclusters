"""Frozen distillation candidates with exact self controls and byte preflight.
Default runs are short (<=100 rounds). --allow-full explicitly permits user-run <=300 rounds.
Resume skips completed, checksum-verified trajectories; it does not resume a partial round.
"""
import argparse
import itertools
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from experiments.external_pilot.prepare import write,read,sha
from experiments.mnist_external_comparison.run import ROOT,save_csv
from experiments.mnist_external_comparison.data import load_images,prepare
from experiments.mnist_cold_start.run import config
from experiments.mnist_soft_teacher.run import configure_threads
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.public_scaling.certification import make_matching
from experiments.relation_research import qflesd_ablation as original
from experiments.relation_research import qflesd_refine as mixed
from experiments.relation_research import poe_distill as normexp_mod
from experiments.relation_research import external_controls


FAMILIES = {
    'esd': ('qflesd_1e3_self','qflesd_1e3_peers','qflesd_1e3_shuffled'),
    'original': ('qflesd_1e3_self','qflesd_1e3_peers','qflesd_1e3_shuffled'),
    'mixed': ('softw_self','mix_4s_peers','mix_4s_shuffled'),
    'normexp': ('esd_self','normexp_peers','normexp_shuffled'),
}


def wire_upper_bound(cfg):
    if tuple(cfg['widths'])!=(128,128,128,256,256,256) or cfg['public_size']!=512 or cfg['classes']!=10:
        raise ValueError('Budget proof is pinned to six 128/256-width clients, 512 public images and 10 clusters')
    p=ScoreProtocol(make_matching(512,cfg['seed']),512,10,tuple(cfg['widths']),4)
    setup=p.traffic.snapshot()['total_bytes']
    p.exchange([np.zeros(256,dtype=np.uint16) for _ in range(6)])
    full_round=p.traffic.snapshot()['total_bytes']-setup
    dense_round=5*(2*(16+256*112)+(16+512*10))
    return int(setup+cfg['rounds']*(full_round+dense_round))


def select_arms(family,baseline=False,negative=False,external=(),include_esd=False):
    own,peer,shuffle=FAMILIES[family]
    extra_esd=['qflesd_1e3_peers'] if (include_esd and peer!='qflesd_1e3_peers') else []
    return (['local_only','baseline_peers'] if baseline else [])+[own]+extra_esd+[peer]+([shuffle] if negative else [])+list(external)


def worker(args):
    seed,part,cfg,data,out,arms,manifest_hash,resume=args
    rows=[];receipts={};initial=None;public_schedule=None
    with threadpool_limits(1):
        dataset=load_images(data,False,False)
        models,inputs,assessment,provenance=prepare(cfg,part,dataset)
        edges=make_matching(cfg['public_size'],seed)
        shared_encoder_digest=external_controls.common.model_digest([m.encoder for m in models])
        shared_model_digest=external_controls.common.model_digest(models)
        for arm in arms:
            is_external=arm in external_controls.METHODS
            path=out/'runs'/f'{seed}_{part}_{arm}.json'
            receipt=path.with_suffix('.sha256.json')
            if resume and path.exists() and receipt.exists():
                saved=read(receipt)
                if saved.get('sha256')!=sha(path):raise ValueError('Run checksum mismatch: '+str(path))
                run=read(path)
                if run['manifest_sha256']!=manifest_hash or run['provenance']!=provenance:
                    raise ValueError('Saved trajectory provenance changed: '+str(path))
            else:
                start=time.perf_counter()
                if is_external:
                    run=external_controls.train_external(arm,seed,part,cfg,models,inputs,assessment)
                else:
                    module=normexp_mod if arm in FAMILIES['normexp'] else (mixed if arm in FAMILIES['mixed'] else original)
                    run=module.train_arm(arm,seed,part,cfg,models,inputs,assessment,edges)
                run.update(provenance=provenance,manifest_sha256=manifest_hash,
                           shared_initial_model_digest=shared_model_digest,
                           method_elapsed_seconds=time.perf_counter()-start,budget_enforced=not is_external,
                           optimizer_steps_per_round=None if is_external else (0 if arm=='local_only' else (2 if arm=='baseline_peers' else 4)),
                           unique_query_rows_per_round=None if is_external else (0 if arm=='local_only' else 256),
                           unique_fixed_edges_per_round=None if is_external else (0 if arm=='local_only' else 128))
                write(path,run);write(receipt,dict(sha256=sha(path)))
            if run['initial']['encoder']!=shared_encoder_digest:
                raise ValueError('Cross-method initial encoder mismatch')
            if run['shared_initial_model_digest']!=shared_model_digest:
                raise ValueError('Shared initial SSL model changed')
            if not is_external:
                if initial is None:initial=run['initial']
                elif run['initial']!=initial:raise ValueError('Paired ESD initial state mismatch')
                schedule=[r['schedule'] for r in run['rows']]
                if arm!='local_only':
                    if public_schedule is None:public_schedule=schedule
                    elif schedule!=public_schedule:raise ValueError('Paired ESD edge selection mismatch')
            actual=run['traffic']['total_bytes']
            if not is_external:
                if arm.endswith('_self') or arm=='local_only':
                    if actual!=0:raise ValueError('Pure-self/local control communicated')
                elif actual>=cfg['max_bytes'] or actual>wire_upper_bound(cfg):
                    raise ValueError('Actual ESD bytes violated the preflight bound')
            receipts[path.name]=sha(path)
            for point in run['evaluations']:
                row=dict(seed=seed,partition=part,arm=arm,round=point['round'],bytes=point['traffic']['total_bytes'],
                         budget_enforced=not is_external,within_byte_limit=point['traffic']['total_bytes']<cfg['max_bytes'])
                for metric in ('encoder','native'):
                    values=[c.get(metric) for c in point['clients']]
                    fields=('acc','nmi','ari','largest','worst','max_largest','min_occupied')
                    if all(v is None for v in values):
                        for field in fields:row[f'{metric}_{field}']=None
                        continue
                    if any(v is None for v in values):raise ValueError('Partially missing metric')
                    for measure in ('acc','nmi','ari','largest'):
                        row[f'{metric}_{measure}']=float(np.mean([v[measure] for v in values]))
                    row[f'{metric}_worst']=min(v['acc'] for v in values)
                    row[f'{metric}_max_largest']=max(v['largest'] for v in values)
                    row[f'{metric}_min_occupied']=min(v['occupied'] for v in values)
                rows.append(row)
    return rows,receipts


def save_comparison_reports(out,rows,arms,family,budget_bytes=120000000):
    reports={}
    peer=FAMILIES[family][1]
    lookup={(r['seed'],r['partition'],r['arm'],r['round']):r for r in rows}
    pairs=[]
    if peer in arms:
        for row in rows:
            if row['arm']!=peer:continue
            for baseline in arms:
                if baseline==peer:continue
                other=lookup.get((row['seed'],row['partition'],baseline,row['round']))
                if other is None:continue
                pairs.append(dict(seed=row['seed'],partition=row['partition'],round=row['round'],method=peer,baseline=baseline,
                                  method_acc_pct=100*row['encoder_acc'],baseline_acc_pct=100*other['encoder_acc'],
                                  acc_delta_pp=100*(row['encoder_acc']-other['encoder_acc']),
                                  method_worst_pct=100*row['encoder_worst'],baseline_worst_pct=100*other['encoder_worst'],
                                  worst_delta_pp=100*(row['encoder_worst']-other['encoder_worst']),
                                  method_bytes=row['bytes'],baseline_bytes=other['bytes'],bytes_saved=other['bytes']-row['bytes'],
                                  baseline_within_byte_limit=other['within_byte_limit']))
    if pairs:
        save_csv(out/'paired.csv',pairs,list(pairs[0]));reports['paired.csv']=sha(out/'paired.csv')
    summary=[]
    last=max(r['round'] for r in rows)
    for arm in arms:
        final=[r for r in rows if r['arm']==arm and r['round']==last]
        summary.append(dict(arm=arm,round=last,cases=len(final),encoder_acc_pct=float(np.mean([r['encoder_acc'] for r in final]))*100,
                            encoder_worst_mean_pct=float(np.mean([r['encoder_worst'] for r in final]))*100,
                            encoder_absolute_min_pct=min(r['encoder_worst'] for r in final)*100,
                            encoder_nmi=float(np.mean([r['encoder_nmi'] for r in final])),
                            encoder_ari=float(np.mean([r['encoder_ari'] for r in final])),
                            native_acc_pct=None if arm in external_controls.METHODS else float(np.mean([r['native_acc'] for r in final]))*100,
                            mean_bytes=float(np.mean([r['bytes'] for r in final])),max_bytes=max(r['bytes'] for r in final),
                            budget_enforced=arm not in external_controls.METHODS,
                            all_within_byte_limit=all(r['within_byte_limit'] for r in final)))
    save_csv(out/'summary.csv',summary,list(summary[0]));reports['summary.csv']=sha(out/'summary.csv')
    budget_rows=[]
    for seed,part,arm in sorted({(r['seed'],r['partition'],r['arm']) for r in rows}):
        trajectory=sorted([r for r in rows if (r['seed'],r['partition'],r['arm'])==(seed,part,arm)],key=lambda r:r['round'])
        eligible=[r for r in trajectory if r['bytes']<budget_bytes]
        if not eligible:continue
        chosen=eligible[-1];final=trajectory[-1]
        budget_rows.append(dict(seed=seed,partition=part,arm=arm,budget_bytes=budget_bytes,
                                last_under_budget_round=chosen['round'],last_under_budget_bytes=chosen['bytes'],
                                last_under_budget_acc_pct=100*chosen['encoder_acc'],
                                last_under_budget_worst_pct=100*chosen['encoder_worst'],
                                full_round=final['round'],full_bytes=final['bytes'],full_acc_pct=100*final['encoder_acc'],
                                full_within_budget=final['bytes']<budget_bytes,
                                unused_budget_bytes=budget_bytes-chosen['bytes']))
    if budget_rows:
        save_csv(out/'budget_comparison.csv',budget_rows,list(budget_rows[0]))
        reports['budget_comparison.csv']=sha(out/'budget_comparison.csv')
    return reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--family',choices=tuple(FAMILIES),default='esd')
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rounds',type=int,default=100)
    p.add_argument('--allow-full',action='store_true')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--seeds',default='1501,1502')
    p.add_argument('--partitions',default='iid,dirichlet_0.1')
    p.add_argument('--include-baseline',action='store_true')
    p.add_argument('--include-esd',action='store_true',help='Include previous ESD peers (qflesd_1e3_peers) for direct paired comparison')
    p.add_argument('--include-negative',action='store_true')
    p.add_argument('--external-baselines',default='',help='Comma-separated Hetero-SSFL,FedMKD')
    p.add_argument('--external-only',action='store_true',help='Run only the requested external baselines')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--no-plots',action='store_true',help='Keep CSV reports but skip plots')
    p.add_argument('--max-bytes',type=int,default=120000000)
    a=p.parse_args()
    if not 1<=a.rounds<=300 or a.jobs<1:p.error('Require 1..300 rounds and positive jobs')
    if a.rounds>100 and not a.allow_full:p.error('Research limit is 100 rounds; user full run explicitly uses --allow-full')
    if a.max_bytes<1:p.error('Positive byte limit required')
    seeds=[int(s) for s in a.seeds.split(',')];parts=a.partitions.split(',')
    if len(set(seeds))!=len(seeds) or len(set(parts))!=len(parts) or any(v not in ('iid','dirichlet_0.1') for v in parts):p.error('Use unique seeds and supported partitions')
    data,out=a.data_dir.resolve(),a.output.resolve()
    if out.is_relative_to(data) or data.is_relative_to(out):p.error('Output must be separate from data')
    external=[name for name in a.external_baselines.split(',') if name]
    if len(set(external))!=len(external) or any(name not in external_controls.METHODS for name in external):p.error('Supported external baselines: Hetero-SSFL,FedMKD')
    if a.external_only and (not external or a.include_baseline or a.include_negative):p.error('External-only requires external baselines and no ESD control flags')
    arms=external if a.external_only else select_arms(a.family,a.include_baseline,a.include_negative,external,a.include_esd)
    cfgs={str(s):dict(config(s,False),public_encoder_lr=.1,rounds=a.rounds,max_bytes=a.max_bytes) for s in seeds}
    bounds={s:wire_upper_bound(cfg) for s,cfg in cfgs.items()} if any(arm not in external_controls.METHODS for arm in arms) else {}
    if any(v>=a.max_bytes for v in bounds.values()):p.error('Conservative per-trajectory bound exceeds requested byte limit')
    dependencies=['experiments/mnist_dense_teacher/run.py','experiments/mnist_trainable_relations/engine.py',
                  'experiments/mnist_soft_teacher/run.py','experiments/mnist_soft_teacher/wire.py',
                  'experiments/public_scaling/codec.py','experiments/public_scaling/protocol.py',
                  'experiments/mnist_cold_start/run.py','experiments/mnist_external_comparison/data.py',
                  'experiments/relation_research/qflesd_ablation.py','experiments/relation_research/qflesd_refine.py','experiments/relation_research/poe_distill.py',
                  'experiments/relation_research/external_controls.py','experiments/external_pilot/common.py',
                  'experiments/external_pilot/hetero.py','experiments/external_pilot/fedmkd.py',
                  'experiments/external_pilot/evaluate.py','experiments/mnist_external_comparison/wire.py',
                  'experiments/relation_research/comparison_plots.py']
    manifest=dict(family=a.family,arms=arms,seeds=seeds,partitions=parts,data_dir=str(data),configs=cfgs,
                  source_sha256=sha(Path(__file__)),dependencies={f:sha(ROOT/f) for f in dependencies},
                  versions=dict(torch=str(torch.__version__),numpy=np.__version__),wire_upper_bounds=bounds,
                  external_configs={name:{s:external_controls.effective_config(cfg,name) for s,cfg in cfgs.items()} for name in external},
                  evaluation='All methods: private-fit KMeans with random_state=seed+101*client; external native head absent',
                  transport='ESD own codec; external existing MNIST CompactWire lossless tensor codec',
                  budget_applies_to='ESD and its internal controls only; external baselines measured, not budget-clipped',
                  note='Bound and actual bytes are per six-client trajectory, not summed over all comparison arms or seeds. Self/local are zero-byte. No TCP/TLS/retransmission/public preprovisioning included.')
    marker=out/'manifest.json'
    if marker.exists():
        if not a.resume or read(marker)!=manifest:p.error('Resume requires identical code/config/environment/data; otherwise choose a fresh output')
    else:
        if out.exists() and any(out.iterdir()):p.error('Use a fresh empty output')
        write(marker,manifest)
    cases=[(s,part,cfgs[str(s)],data,out,arms,sha(marker),a.resume) for s,part in itertools.product(seeds,parts)]
    with ProcessPoolExecutor(max_workers=min(a.jobs,len(cases)),initializer=configure_threads) as pool:
        results=list(pool.map(worker,cases))
    rows=[];receipts={}
    for rr,hh in results:rows+=rr;receipts.update(hh)
    save_csv(out/'curves.csv',rows,list(rows[0]))
    reports=save_comparison_reports(out,rows,arms,a.family,a.max_bytes)
    reports['curves.csv']=sha(out/'curves.csv')
    if not a.no_plots:
        try:
            from experiments.relation_research.comparison_plots import make_plots
            for path in make_plots(out,rows,arms,a.max_bytes):
                reports[path.relative_to(out).as_posix()]=sha(path)
        except ImportError as exc:
            write(out/'plot_status.json',dict(generated=False,reason=str(exc)))
            reports['plot_status.json']=sha(out/'plot_status.json')
            print('CSV complete; plot library missing:',exc,flush=True)
    write(out/'completed.json',dict(manifest_sha256=sha(marker),runs=receipts,report_sha256=sha(out/'curves.csv'),reports=reports,
                                     completed_trajectories=len(receipts),planned_trajectories=len(cases)*len(arms)))
    print('Completed frozen distillation comparison',out,flush=True)


if __name__=='__main__':main()
