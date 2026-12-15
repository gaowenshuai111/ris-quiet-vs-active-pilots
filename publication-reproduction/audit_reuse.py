"""Recompute recorded results without running a decoder. Pass the ZIP directory."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from io import BytesIO
from binascii import crc_hqx
from csv import DictReader
import sys
import numpy as np
from scipy.stats import t

if not __debug__:
    raise RuntimeError('Run Python without -O: audit assertions must be active.')
base = Path(sys.argv[1])
for line in Path(__file__).with_name('REUSE_SHA256SUMS.txt').read_text().splitlines():
    digest, name = line.split()
    p = base / name
    assert sha256(p.read_bytes()).hexdigest() == digest, name
    with ZipFile(p) as z:
        assert z.testzip() is None
        if 'SHA256SUMS.txt' in z.namelist():
            for inner in z.read('SHA256SUMS.txt').decode().splitlines():
                h, f = inner.split(maxsplit=1)
                assert sha256(z.read(f)).hexdigest() == h, (name, f)
    print('Verified', name)

def records(z, name):
    return list(DictReader(z.read(name).decode().splitlines()))

def rapid(z, name):
    rows = [r for r in records(z, name) if r['case']=='rapid' and float(r['db'])==0]
    by_key = {(int(r['path']), r['arm']): tuple(int(r[k]) for k in ('eligible','errors','missed')) for r in rows}
    assert len(rows)==len(by_key)==96*13
    return by_key

with ZipFile(base/'Paired_Deviations_Replication.zip') as z, ZipFile(base/'Paired_Deviations_Windows_Replication_Results.zip') as w:
    raw = z.read('principal_experiments/Pinned_Main_Experiments.zip')
    assert sha256(raw).hexdigest()=='e1c04ba4f28c27d9fbcea57404469a73a416c2b558e011ab7f7276dc9dd1c18d'
    with ZipFile(BytesIO(raw)) as s:
        assert rapid(s,'full28.csv') == rapid(w,'regenerated/full28.csv')
    print('Windows vs pinned Rapid-D: 1248/1248 aggregate rows matched')

def crc(words):
    packed = np.packbits(words[:,:120],axis=1)
    return np.array([crc_hqx(row[:13].tobytes(),65535)==int.from_bytes(row[13:].tobytes(),'big') for row in packed])

z = ZipFile(base/'Survivor_Prefix_Reuse.zip')
for i, expected in enumerate([(5904,5923,5925),(5926,5942,5944)]):
    a = np.load(BytesIO(z.read(f'hold{i}.npz')), allow_pickle=False)
    b = np.load(BytesIO(z.read(f'tripleresult{i}.npz')), allow_pickle=False)
    mask, truth = a['mask'], a['truth']
    assert len(mask)==96*72 and mask.sum()==(1556,1551)[i]
    assert np.array_equal(mask,~crc(a['prior']))
    for key in ('words','status','cost'):
        assert np.array_equal(b[key][1],b[key][2])
    for k in (1,3,4):
        word = a['prior'].copy()
        word[mask] = b['words'][k]
        ok = crc(word)
        assert np.array_equal(ok[mask],b['status'][k]==1)
        good = ok & (truth[:,:104]==word[:,:104]).all(1)
        if k==1:
            ref = good
        assert good.sum()==expected[(1,3,4).index(k)] and not np.any(ok & ~good) and not np.any(ref & ~good)
        y = (good.astype(int)-ref).reshape(96,72).mean(1)*100
        margin = t.isf(.05/(2*4),95)*y.std(ddof=1)/np.sqrt(96)
        print('Table III: case, arm, C/W/E, difference and CI (pp)',i,k,good.sum(),0,len(ok)-ok.sum(),np.round([y.mean(),y.mean()-margin,y.mean()+margin],4))
arms = (1,5,6,2,3,4,13)
for seed in (24025,24026):
    rows = records(z, f'tripletime{seed}.csv')
    data = {(int(r['case']),int(r['rep']),int(r['arm'])):float(r['ns']) for r in rows}
    assert len(data)==len(rows)==2*7*31
    for i in (0,1):
        x = {k:np.array([data[i,j,k] for j in range(31)]) for k in arms}
        assert all(np.all(np.isfinite(a)&(a>0)) for a in x.values())
        print('Table S6: process, case, medians (us) in table order', seed,i,np.round([np.median(x[k])/1000 for k in arms],3))
        for ref in (1,5,6,13):
            print('  R3 vs',ref,'savings Q1/median/Q3 (%)',np.round(np.percentile(100*(1-x[3]/x[ref]),[25,50,75]),3))
rows = records(z,'noise.csv')
d = {(int(r['db']),int(r['batch']),int(r['mode'])):(int(r['correct']),int(r['wrong'])) for r in rows}
assert len(rows)==len(d)==1024
for db in (0,2):
    for k in (1,2,3,4):
        print('Direct AWGN: dB, arm, C/W',db,k,np.sum([d[db,j,k] for j in range(128)],axis=0))
