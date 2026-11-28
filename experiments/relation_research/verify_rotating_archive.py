"""Verify published files and original ZIP receipts without extraction or training."""
import argparse,hashlib,json,zipfile
from pathlib import Path,PureWindowsPath

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);a=p.parse_args()
 checks=json.loads((a.results/'archive_checksums.json').read_text(encoding='utf-8'))
 for name,digest in checks.items():
  assert hashlib.sha256((a.results/name).read_bytes()).hexdigest()==digest,name
 with zipfile.ZipFile(a.results/'complete_run.zip') as archive:
  assert archive.testzip() is None
  completed=json.loads(archive.read('completed.json'))
  for name,digest in list(completed['runs'].items())+list(completed['reports'].items()):
   normalized=PureWindowsPath(name).as_posix()
   assert hashlib.sha256(archive.read(normalized)).hexdigest()==digest,normalized
  for name in completed['runs']:
   run=json.loads(archive.read(PureWindowsPath(name).as_posix()))
   assert run['evaluations'][-1]['round']==300
   nodes=[n for n in run['node_traffic'] if n['round']==300]
   assert len(nodes)==6
   assert sum(n['cumulative_total_bytes'] for n in nodes)==2*run['traffic']['total_bytes']
 print('Verified published files,',len(completed['runs']),'300-round runs,',len(completed['reports']),'original reports and node/network accounting.')
if __name__=='__main__':main()
