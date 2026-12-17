import random
r=random.Random(510170)
tot=0
for case in range(10000):
 n=r.randint(1,255)
 times=r.sample(range(256),n)
 roots=[];child={t:[] for t in times}
 for i,t in enumerate(times):
  parents=[p for p in times[:i] if p>t]
  if parents and r.random()>.12:child[r.choice(parents)].append(t)
  else:roots.append(t)
 seq=[];target={}
 def emit(t,anc):
  target[t]=[t]+anc
  for c in sorted(child[t],reverse=True):emit(c,target[t])
  seq.append(t)
 for t in sorted(roots,reverse=True):emit(t,[])
 for i,t in enumerate(seq):
  a=[t]
  for x in seq[i+1:]:
   if x>a[-1]:a.append(x)
  assert a==target[t];tot+=1
print(tot)
