from pathlib import Path
import numpy as np, cv2,json, re
from collections import Counter
cv2.setNumThreads(1)
data=json.loads(Path("refs.json").read_text("utf8"))
def truth(q):
 p=Path(q['path'])
 ls=p.with_suffix('.txt').read_text().splitlines()
 xs,ys=[np.fromstring(s.replace(',',' '),sep=' ',dtype=int) for s in ls[1:3]]
 dots=[]
 for s in ls[3:]:
  if not s.strip(): continue
  r,c,*bits=map(int,s.split())
  for i,b in enumerate(bits):
   if b:dots.append((xs[2*c-2+i//3],ys[3*r-3+i%3]))
 return np.array(dots),xs,ys
def gray(q):return cv2.imread(q['path'],0)
def summary():
 t={'recto':[],'verso':[]}
 for q in data:
  if q['dataset_id']!='dsbi' or q['grupo']!='desarrollo':continue
  a=gray(q)
  pos,xs,ys=truth(q)
  boxes=np.array([a[y-10:y+11,x-10:x+11] for x,y in pos if x>10 and y>10 and x<a.shape[1]-11 and y<a.shape[0]-11])
  print(q['page'][0:4],q['side'][:1],len(pos), np.round(np.percentile(boxes[:,6:9,8:13].mean((1,2))-boxes[:,12:15,8:13].mean((1,2)),[1,10,50,90,99])).astype(int), 'pitch',*[np.round(np.median(np.diff(arr[::step])),1) for arr,step in [(xs,2),(ys,3)]], 'span',np.median(np.diff(xs)[::2]),np.median(np.diff(ys)[::3]))
  t[q['side']].append(boxes.mean(0))
 for k,m in t.items():
  a=np.mean(m,0)
  print(k,a[:,10].astype(int),a.max(),a.min())
  print((a[::2,::2]-np.median(a)).astype(int))
  np.save(k+'.npy',a.astype(np.float32))
 g=[q for q in data if q['dataset_id']=='ibero' and q['grupo']=='validacion']
 cv2.imwrite('val.png',np.vstack([np.hstack([cv2.resize(gray(q),(114,114),interpolation=cv2.INTER_AREA) for q in g[i:i+7]]) for i in range(0,35,7)]))
 print([q['ref'][0] for q in g[:35]])
if __name__=='__main__':summary()
