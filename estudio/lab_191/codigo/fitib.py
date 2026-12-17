from pathlib import Path
import json, cv2,numpy as np
from collections import Counter
import ib
cv2.setNumThreads(1)
def align(a):
 # Orientar las muestras aumentadas de entrenamiento según la dirección de iluminación.
 small=cv2.resize(a,(160,160),interpolation=cv2.INTER_AREA)
 def score(b):
  g=cv2.GaussianBlur(b.astype('f'),(0,0),2)
  d=(g[10:]-g[:-10])
  return np.percentile(d,99.85)-np.percentile(-d,99.85)
 turn=int(np.argmax([score(np.rot90(small,t)) for t in range(4)]))
 return np.ascontiguousarray(np.rot90(a,turn))
def fit():
 data=json.loads(Path('refs.json').read_text('utf8'))
 train=[q for q in data if q['dataset_id']=='ibero' and q['grupo']=='desarrollo']
 val=[q for q in data if q['dataset_id']=='ibero' and q['grupo']=='validacion']
 # Detectar plantillas recurrentes del corpus con morfología distinta del código canónico.
 raw=ib.library([(c,c) for c in range(1,64) if c.bit_count()<6])
 base=ib.sets
 tr=[(align(cv2.imread(q['path'],0)),q['ref'][0]) for q in train]
 ib.sets=raw
 obs=Counter()
 for a,label in tr:
  p,s=ib.candidates(a,[1,2.,5,.4])
  if (s>=.48).sum()!=label.bit_count():continue
  costs=ib.solve(p,s,[1,2.,5,.4],True)
  if costs and costs[0][0]<18 and costs[0][1] not in ib.letters and costs[0][1].bit_count()==label.bit_count():
   obs[costs[0][1],label]+=1
 print('otros',obs,flush=True)
 extra=[k for k,n in obs.items() if n>=2 and sum(1 for u,v in obs if u==k[0])==1]
 ib.sets=ib.library([(c,c)for c in ib.letters]+extra)
 # Selección por remuestreo del desarrollo. La validación se mantiene separada.
 pa=[]; errors=[]
 for sd,dy in [(1.6,4),(1.9,5),(2.2,5),(2.4,6),(2,4),(1.8,6)]:
  cand=[(ib.candidates(a,[1,sd,dy,.4]),c) for a,c in tr]
  for th in [.29,.36,.41,.48,.53]:
   v=[1,sd,dy,th]
   pa.append(v);errors.append([int(ib.solve(p,s,v)!=c) for (p,s),c in cand])
 final={}
 for seed in (42,123,2026):
  rng=np.random.default_rng(seed)
  index=rng.choice(len(tr),len(tr))
  err=np.array(errors)[:,index].sum(1)
  best=np.where(err==err.min())[0]
  arg=int(rng.choice(best));final[str(seed)]=pa[arg]
  print(seed,pa[arg],sum(errors[arg]),'val',[(i,q['ref'][0],c) for i,q in enumerate(val) if (c:=ib.ibread(cv2.imread(q['path'],0),pa[arg]))!=q['ref'][0]][:10],flush=True)
 Path('calib.json').write_text(json.dumps(dict(params=final,extra=extra)),encoding='utf8')
if __name__=='__main__':fit()
