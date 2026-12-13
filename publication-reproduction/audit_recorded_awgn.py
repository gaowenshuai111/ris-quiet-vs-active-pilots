"""Only parse existing archives. Python 3.12.16 + NumPy 2.3.5. Do not use -O."""
import csv,sys,json,hashlib
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO,StringIO
from fractions import Fraction as F
import numpy as np
def checked(blob,sha):
    assert hashlib.sha256(blob).hexdigest()==sha
    return ZipFile(BytesIO(blob))
def rows(z,name):
    return csv.DictReader(StringIO(z.read(name).decode()))
def save(file,data):
    with open(file,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(data)
h=checked(Path(sys.argv[1]).read_bytes(),'afe0203edee7b0df6b35d17bb9efdb567f4f11e9b2dfa0dd7b90ee96737bc40f')
c=checked(Path(sys.argv[2]).read_bytes(),'bde72748585ba29ecf0bacdc683ad64bc5d1478680995cc80edfdcbc256ce983')
a=checked(h.read('Paired_Deviations_AWGN_Deadline_Integrity.zip'),'456ee06e2eeec5405214a61bc267c119f648894a5d0cfac48ec145d4e88d3f94')
m=checked(c.read('Paired_Deviations_Matched_Integrity.zip'),'62a28704a1f569eeccf21a1624bc33eca713cf63513ad3e83a129860fea49ca8')
p=checked(h.read('Paired_Deviations_Locked_Policy_Validation.zip'),'98d21a3f45d9e94fb54b82e9ad50f37167007111f006ff6e1c46d5d4fbab3499')
assert b'memcpy(u,f.buffer+index*L,L)' in p.read('policy.c').splitlines()[162]
assert b'consumer_done[i]=now_ns()-start' in p.read('policy.c').splitlines()[167]
assert b'code=np.where(finish>=b,3,gold[k][1])' in p.read('run.py')
rc={(x['run'],int(x['db']),int(x['budget_us']),x['endpoint'],x['arm']):list(map(int,[x[k] for k in 'CWE'])) for x in rows(a,'results/cells.csv') if x['cohort']=='pooled'}
for end in ('strict','copy'):
    out=[]
    for db in (0,1):
        for us in (10,15):
            for run in ('primary','repeat'):
                rec=dict(dB=db,us=us,run=run,endpoint=end,N=65536)
                arms=json.loads(a.read(run+'/meta.json'))['arms']
                for arm in ('P8','P16','L32-tag'):
                    i=arms.index([arm,us*1000])
                    v=np.zeros(3,dtype=np.int64)
                    for seed in [81275001+10*db,81275003+10*db]:
                        with np.load(BytesIO(a.read(f'{run}/{seed}.npz')),allow_pickle=False) as f:
                            dt=f['elapsed'][i].astype(np.int64)
                            ref=f['reference_code'][i%3]
                            assert np.array_equal(f['code'][i],np.where(dt>=us*1000,2,ref))
                            if end=='copy': dt+=f['copy_lag'][i].astype(np.int64)
                            v+=np.bincount(np.where(dt>=us*1000,2,ref).ravel(),minlength=3)
                    assert v.sum()==65536 and v.tolist()==rc.pop((run,db,us,end,arm))
                    rec.update({arm+'_'+k:n for k,n in zip('CWE',v)})
                out.append(rec)
    save('awgn_'+end+'.csv',out)
assert not rc
stats=[]
for db in range(4):
    raw=list(rows(m,f'awgn/awgn_{db}dB.csv'))
    rec=dict(dB=db,N=524288)
    for arm in ('L8','P8','L32'):
        data=[r for r in raw if r['method']==arm]
        assert [int(r['batch']) for r in data]==list(range(256))
        totals=[sum(int(r[k]) for r in data) for k in ('correct','wrong_accept','erased')]
        assert sum(totals)==524288
        rec.update({arm+'_'+k:n for k,n in zip('CWE',totals)})
    q=F(rec['P8_C']-rec['L8_C'],rec['L32_C']-rec['L8_C'])
    expected=rec['L8_W']+q*(rec['L32_W']-rec['L8_W'])
    control=next(x for x in rows(m,'results/matched.csv') if int(x['dB'])==db and x['policy']=='depth')
    assert F(control['probability_exact'])==q and abs(float(control['expected_U_policy'])-float(expected))<1e-10
    rec.update(q=q,expected_W_fraction=expected,expected_W=float(expected))
    stats.append(rec)
save('matched_untimed.csv',stats)
