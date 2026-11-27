"""Analyse completed short research; no training imports or operations."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def analyse(base):
    receipt = json.loads((base / 'completed.json').read_text(encoding='utf-8'))
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(base / 'manifest.json') == receipt['manifest_sha256']
    assert digest(base / 'curves.csv') == receipt['report_sha256']
    for name, sha in receipt['runs'].items():
        assert digest(base / 'runs' / name) == sha
    with (base / 'curves.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    lookup = {(r['seed'], r['partition'], r['variant'], r['scope'], int(r['round'])):r for r in rows}
    checkpoints = sorted({int(r['round']) for r in rows if int(r['round']) >= 20})
    results = []
    for rnd in checkpoints:
        for r in rows:
            if int(r['round']) != rnd or r['scope'] != 'peers':
                continue
            k = (r['seed'],r['partition'])
            b = lookup[(*k,'baseline','peers',rnd)]
            a = dict(seed=r['seed'],partition=r['partition'],variant=r['variant'],round=rnd,bytes=int(r['bytes']))
            for metric in ('encoder_acc','native_acc','encoder_worst','native_worst'):
                a[metric+'_pct'] = 100 * float(r[metric])
                a[metric+'_vs_baseline_pp'] = 100 * (float(r[metric])-float(b[metric]))
            self_row = lookup.get((*k,r['variant'],'self',rnd))
            base_self = lookup.get((*k,'baseline','self',rnd))
            if self_row:
                a['encoder_peer_self_pp'] = 100 * (float(r['encoder_acc'])-float(self_row['encoder_acc']))
                a['native_peer_self_pp'] = 100 * (float(r['native_acc'])-float(self_row['native_acc']))
            if self_row and base_self:
                a['encoder_cross_interaction_pp'] = a['encoder_peer_self_pp']-100*(float(b['encoder_acc'])-float(base_self['encoder_acc']))
            results.append(a)
    return dict(directory=str(base),checksum_ok=True,cases=results)


def main():
    p=argparse.ArgumentParser();p.add_argument('directories',nargs='+',type=Path);args=p.parse_args()
    for base in args.directories:
        result=analyse(base)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        (base/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
