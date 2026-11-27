"""Checksum/provenance checked normalisation study comparison; no training."""
import argparse
import csv
from pathlib import Path
import statistics
from experiments.external_pilot.prepare import read,write,sha


def load_directory(path):
    receipt=read(path/'completed.json')
    if sha(path/'manifest.json')!=receipt['manifest_sha256'] or sha(path/'curves.csv')!=receipt['report_sha256']:raise ValueError('Report checksum mismatch')
    for name,digest in receipt['runs'].items():
        if sha(path/'runs'/name)!=digest:raise ValueError('Run checksum mismatch')
    for name,digest in receipt.get('diagnostics',{}).items():
        if sha(path/'diagnostics'/name)!=digest:raise ValueError('Diagnostic checksum mismatch')
    with (path/'curves.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    return rows,receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('study',type=Path)
    p.add_argument('--reference',type=Path,default=Path('D:/dsh playground/runs/esd_controls_full_20261126_050737'))
    p.add_argument('--old-candidate',type=Path,default=Path('D:/dsh playground/research_runs/poe100_screen'))
    a=p.parse_args();rows,receipt=load_directory(a.study)
    reference,reference_receipt=load_directory(a.reference)
    candidate,candidate_receipt=load_directory(a.old_candidate)
    alias={'qflesd_1e3_self':'esd_self','qflesd_1e3_peers':'esd_peers'}
    index={}
    for origin in [reference,candidate,rows]:
        for r in origin:
            arm=alias.get(r['arm'],r['arm']);key=(r['seed'],r['partition'],arm,int(r['round']))
            index[key]=r
    results=[]
    final=max(int(r['round']) for r in rows)
    for r in rows:
        rnd=int(r['round'])
        if rnd not in (50,final) or r['arm'] in ('esd_self','esd_peers') or r['arm'].endswith('_shuffled'):continue
        context=(r['seed'],r['partition']);raw=index.get((*context,'esd_peers',rnd));own=index.get((*context,'esd_self',rnd))
        if raw is None or own is None:continue
        # Verify reference initial states and actual image tensors for old contexts.
        if r['seed'] in ('1501','1502'):
            trial=read(a.study/'runs'/f'{r["seed"]}_{r["partition"]}_{r["arm"]}.json')
            base=read(a.reference/'runs'/f'{r["seed"]}_{r["partition"]}_qflesd_1e3_peers.json')
            if trial['initial']!=base['initial'] or trial['provenance']['inputs_sha256']!=base['provenance']['inputs_sha256']:raise ValueError('Historical reference not paired')
            if [x['schedule'] for x in trial['rows']] != [x['schedule'] for x in base['rows'][:len(trial['rows'])]]:raise ValueError('Reference sampling mismatch')
        item=dict(seed=r['seed'],partition=r['partition'],arm=r['arm'],round=rnd,encoder_acc_pct=100*float(r['encoder_acc']),bytes=int(r['bytes']))
        for metric in ('encoder_acc','encoder_worst','native_acc','native_worst','encoder_nmi','encoder_ari'):
            item[metric+'_vs_esd_pp']=100*(float(r[metric])-float(raw[metric]))
            item[metric+'_vs_self_pp']=100*(float(r[metric])-float(own[metric]))
        results.append(item)
    summary=[]
    for arm,rnd in sorted({(r['arm'],r['round']) for r in results}):
        for part in ('all','iid','dirichlet_0.1'):
            selected=[r for r in results if r['arm']==arm and r['round']==rnd and (part=='all' or r['partition']==part)]
            if not selected:continue
            numeric=[k for k,v in selected[0].items() if isinstance(v,float)]
            summary.append(dict(arm=arm,round=rnd,partition=part,cases=len(selected),**{k:statistics.mean(r[k] for r in selected) for k in numeric}))
    output=dict(study=str(a.study),checksums_and_pairing_valid=True,cases=results,summary=summary)
    write(a.study/'analysis.json',output)
    for r in summary:
        print(r['arm'],r['round'],r['partition'],'enc vs ESD/self',round(r['encoder_acc_vs_esd_pp'],3),round(r['encoder_acc_vs_self_pp'],3),'worst vs ESD/self',round(r['encoder_worst_vs_esd_pp'],3),round(r['encoder_worst_vs_self_pp'],3),flush=True)


if __name__=='__main__':main()
