from det import *
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
import json
dev=[q for q in json.loads(Path("refs.json").read_text('utf8')) if q['dataset_id']=='dsbi' and q['grupo']=='desarrollo']
models=loadmodels(Path('.'))
def run(i,th=.58):
 a=np.load('dev%d.npz'%i);p=a['p']; x=normalize(a['f'])
 scores=np.mean([predict(x,W) for W in models.values()],axis=0)
 y=dev[i]['ref']
 pp,xs,ys,ok=readgrid(p,scores,th,True)
 pred=pp[pp>0].tolist()
 e=L.distance(y,pred)
 print(i,dev[i]['page'],dev[i]['side'][0],len(y),len(pred),e,round(100*e/len(y),2),'dots',len(a['pts']),sum(scores>th),sum(ok),'grid',len(xs)//2,len(ys)//3,flush=True)
 return len(y),e
if __name__=='__main__':
 import sys
 A=[run(i,float(sys.argv[1]) if len(sys.argv)>1 else .58) for i in range(len(dev))]
 print('TOTAL', np.sum(A,axis=0),np.mean([b/a for a,b in A])*100)
