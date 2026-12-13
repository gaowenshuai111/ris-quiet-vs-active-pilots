"""Recompute exact observed-arm lambda intervals from two frozen raw logs."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO,StringIO
import csv,gzip,hashlib,json,sys
import numpy as np

def archive(folder,name,digest):
    path=(Path(sys.argv[1]) if len(sys.argv)>1 else Path('..')/folder)/('Paired_Deviations_'+name+'.zip')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
    return ZipFile(path)
data=defaultdict(dict)
def add(key,arm,counts,reps):
    c,w,e=map(int,counts)
    assert arm not in data[key] and c+w+e==(6912*15 if reps==15 else 65536)
    data[key][arm]=(c,w,e,reps)
with archive('round-four-integrity','AWGN_Deadline_Integrity','456ee06e2eeec5405214a61bc267c119f648894a5d0cfac48ec145d4e88d3f94') as z:
    expected={(a['run'],a['db'],a['endpoint'],int(a['budget_us']),a['arm']):[int(a[k]) for k in 'CWE']
              for a in csv.DictReader(StringIO(z.read('results/cells.csv').decode())) if a['cohort']=='pooled'}
    for run in ['primary','repeat']:
        modes=json.loads(z.read(run+'/meta.json'))['arms']
        for db in (0,1):
            totals=defaultdict(lambda: np.zeros(3,dtype=np.int64))
            for seed in (81275001+10*db,81275003+10*db):
                with np.load(BytesIO(z.read(f'{run}/{seed}.npz')),allow_pickle=False) as f:
                    code,elapsed,lag,ref=[f[a].astype(np.int64) for a in ('code','elapsed','copy_lag','reference_code')]
                    assert code.shape==(6,16,2048) and (lag>=0).all()
                    for j,(name,ns) in enumerate(modes):
                        for end,dt in [('strict',elapsed[j]),('copy',elapsed[j]+lag[j])]:
                            x=np.where(dt>=ns,2,ref[j%3])
                            if end=='strict': assert np.array_equal(x,code[j])
                            totals[end,ns//1000,name]+=np.bincount(x.ravel(),minlength=3)
            for (end,b,name),v in totals.items():
                assert expected.pop((run,str(db),end,b,name))==v.tolist()
                add(('AWGN',str(db)+'dB',run,end,b),name,v,1)
    assert not expected
with archive('round-four-policy','Locked_Policy_Validation','98d21a3f45d9e94fb54b82e9ad50f37167007111f006ff6e1c46d5d4fbab3499') as z:
    for run in ('validation','validation-repeat'):
        def rows(path):
            return csv.reader(StringIO(gzip.decompress(z.read(run+'/'+path+'.csv.gz')).decode()))
        ref=defaultdict(dict)
        r=rows('reference_arrivals');next(r)
        for c,k,i,j,elig,o in r:
            a=ref[c,int(k)]
            assert (i,j) not in a
            a[i,j]=int(o) if int(elig)==0 else -1
        assert len(ref)==6 and all(len(a)==6912 for a in ref.values())
        timed=defaultdict(dict)
        r=rows('timed_eligible');next(r)
        for c,s,_,k,b,i,j,_,_,dt,_,o in r:
            assert (int(o)==3)==(int(dt)>=int(b))
            a=timed[c,int(k),int(b),int(s)]
            assert (i,j) not in a and ref[c,int(k)][i,j]==-1
            a[i,j]=int(o)
        for c,block in json.loads(z.read(run+'/summary.json'))['summary'].items():
            for x in block['rows']:
                k,b=x['mode'],x['deadline_ns']
                a=ref[c,k]
                v=np.zeros(4,dtype=np.int64)
                for s in range(15):
                    updates=timed.pop((c,k,b,s))
                    allcodes=list((a|updates).values())
                    tmp=np.bincount(allcodes,minlength=4)
                    assert tmp.tolist()==x['arrivals_per_sweep'][s]
                    v+=tmp
                add(('heldout',c,run,'copy',b//1000),{-16:'P16',16:'L16-tag',32:'L32-tag'}[k],(v[0],v[1],sum(v[2:])),15)
        assert not timed

def bounds(a,d):
    c,w,*_=d[a]
    lo,hi=F(0),None
    for b,z,*_ in d.values():
        if w==z:
            if b>c:return None
            continue
        price=F(c-b,w-z)
        if w<z:lo=max(lo,price)
        else:hi=price if hi is None else min(price,hi)
    return None if hi is not None and lo>hi else (lo,hi)

def verify(d,intervals):
    # Independently enumerate pairwise intersections; include all ties and an unbounded ray.
    pts={F(0)}
    for (c,w,*_),(b,z,*_) in combinations(d.values(),2):
        if w!=z and F(c-b,w-z)>=0:pts.add(F(c-b,w-z))
    g=sorted(pts)
    for t in g+[(l+r)/2 for l,r in zip(g,g[1:])]+[g[-1]+1]:
        score={a:c*t.denominator-w*t.numerator for a,(c,w,*_) in d.items()}
        assert {a for a in d if score[a]==max(score.values())}=={a for a,h in intervals.items() if h and h[0]<=t and (h[1] is None or t<=h[1])}
assert len(data)==24
with open('portfolio.csv','w',newline='') as fp:
    out=csv.writer(fp,lineterminator='\n')
    out.writerow('dataset condition run endpoint us arm sweeps C_sum W_sum E_sum C_mean W_mean E_mean lo hi'.split())
    for key,d in sorted(data.items()):
        assert len(d)==3
        intervals={a:bounds(a,d) for a in d}
        verify(d,intervals)
        for a,(c,w,e,n) in sorted(d.items()):
            h=intervals[a]
            out.writerow([*key,a,n,c,w,e,F(c,n),F(w,n),F(e,n),*([h[0],'inf' if h[1] is None else h[1]] if h else ['none','none'])])
        print(*key,' | '.join(f'{h[0]}:{a}' for a,h in sorted(intervals.items(),key=lambda x:x[1][0] if x[1] else -1) if h))
