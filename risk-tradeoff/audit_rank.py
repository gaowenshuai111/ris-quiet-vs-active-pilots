"""Reproduce the 512-event truth-pair results by later seed rank."""
import csv,gzip,io,sys,hashlib
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
p=Path(sys.argv[1])
assert hashlib.sha256(p.read_bytes()).hexdigest()=='bde72748585ba29ecf0bacdc683ad64bc5d1478680995cc80edfdcbc256ce983'
with ZipFile(p) as z:
 raw=z.read('Paired_Deviations_Seed_Order_Geometry.zip')
with ZipFile(io.BytesIO(raw)) as zz:
 def tab(name):
  return list(csv.DictReader(io.StringIO(gzip.decompress(zz.read(name)).decode())))
 geo=tab('geometry.csv.gz')
 obs=tab('outcomes.csv.gz')
key=lambda r:(r['cohort'],r['traj'],r['packet'])
rank={key(r):int(r['latest_rank']) for r in geo if r['inside_P8']=='1' and r['deviations']=='2'}
assert len(rank)==129
out={key(r):int(r['correct']) for r in obs if r['cap']=='512' and r['method']=='P8'}
n=Counter(rank.values());c=Counter()
for k,r in rank.items():c[r]+=out[k]
assert (sum(c[i] for i in (1,2)),n[1]+n[2])==(91,95)
assert (sum(c[i] for i in range(3,9)),sum(n[i] for i in range(3,9)))==(4,34)
print('later_rank,correct,total')
for i in range(1,9): print(i,c[i],n[i],sep=',')
