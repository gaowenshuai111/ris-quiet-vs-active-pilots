"""Inspect recorded artifacts only. Usage: python verify_cross_platform.py path-to-Windows-results.zip path-to-Rapid_D_Alignment.zip path-to-Survivor_Prefix_Reuse.zip"""
import csv, hashlib, io, sys, zipfile
from collections import defaultdict
import numpy as np
from pathlib import Path

def check(name, expected):
    h=hashlib.sha256(Path(name).read_bytes()).hexdigest()
    assert h==expected,(h,expected)
    return zipfile.ZipFile(name)

def arr(z,n):
    return np.load(io.BytesIO(z.read(n+'.npz')), allow_pickle=False)

w=check(sys.argv[1],'9a09a7dbd69cb0d5dc8644d71f28b8a933633b977b9e991a8bacaecbf76c6800')
rows=list(csv.DictReader(w.read('regenerated/full28.csv').decode().splitlines()))
assert len(rows)==96*13==len(set((r['path'],r['arm']) for r in rows))
elig=defaultdict(set)
for r in rows:
    assert r['case']=='rapid' and float(r['db'])==0
    elig[int(r['path'])].add(int(r['eligible']))
assert sorted(elig)==list(range(96)) and len(set(r['arm'] for r in rows))==13
assert all(len(c)==1 for c in elig.values())
flags=np.frombuffer(w.read('regenerated/eligible_all.u8'),'u1')
assert np.array_equal(flags.reshape(96,72).sum(1),[min(elig[i]) for i in range(96)])
assert flags.sum()==1504
print('Rapid-D: 96 x 13 aggregate rows; eligible counts across 96 trajectories:',int(flags.sum()))
z=check(sys.argv[2],'4f4022d6b51af22536ddf8309a911a93d22cb7c928fbd2e27b4a4a911438183f')
mask=np.frombuffer(z.read('frozen-rapid-d/eligible_all.u8'),'u1')
prior=np.frombuffer(z.read('frozen-rapid-d/prior_word_all.u8'),'u1').reshape(-1,122)
X=np.frombuffer(z.read('frozen-rapid-d/soft.f64le'),'<c16').reshape(-1,122)
for k,target in enumerate([(1504,223,1060),(1539,12,102),(1537,0,0)]):
    r=arr(z,'mode%d'%k)
    assert r['mask'].shape==mask.shape==(6912,) and r['prior'].shape==prior.shape==(6912,122)
    if k==0:assert np.array_equal(r['mask'],flags)
    result=(int(r['mask'].sum()),int((r['mask']!=mask).sum()),int((r['prior']!=prior).any(1).sum()))
    assert result==target
    print('S5: mode',k,'eligible, flags, words:',result)
print('Aligned soft inputs: max abs, relative L2:',np.max(np.abs(r['x']-X)),np.linalg.norm(r['x']-X)/np.linalg.norm(X))
z=check(sys.argv[3],'702663298bdc7f03b066eef27788180371c5bbb8a7a17124168b3ce5635ba364')
for i in (0,1):
    x=arr(z,'hold%d'%i)['x']
    a=np.full((len(x),4),np.inf)
    a[:,0]=0
    H=[];G=[];Q=np.array([[0,1],[2,3],[0,1],[2,3]])
    for v in x.T:
        u=a[:,Q]-np.array([v.real+v.imag,v.imag-v.real,-v.real-v.imag,v.real-v.imag]).T[:,:,None]*[1,-1]
        H.append(u.argmin(2));a=u.min(2)
        with np.errstate(invalid='ignore'):G.append(abs(u[:,:,0]-u[:,:,1]))
    q=np.zeros(len(x),int);m=[];idx=np.arange(len(x))
    for t in reversed(range(122)):
        m.append(G[t][idx,q]);q=Q[q,H[t][idx,q]]
    margins=np.sort(np.array(m).T,axis=1)
    print('Exploratory cohort:',i,'calls',len(x),'seeds tied out at cutoff:',int(np.sum(margins[:,7]==margins[:,8])))
    assert np.all(margins[:,7]<margins[:,8])
