from pathlib import Path
import numpy as np
from det import normalize
import time
def load():
 xs=[];ys=[];g=[]
 for i in range(35):
  with np.load('dev%d.npz'%i) as a:
   d=a['d']; ok=(d<7)|(d>11)
   xs.append(normalize(a['f'][ok]));ys.append((d[ok]<7).astype('f'))
   g.extend([i]*int(ok.sum()))
 return np.vstack(xs),np.concatenate(ys).reshape(-1,1),np.array(g)
def train(x,y,g,seed):
 rng=np.random.default_rng(seed)
 W=[(rng.normal(size=(n,k))*np.sqrt(2/n)).astype('f') if n>1 else np.zeros((1,k),'f') for n,k in [(x.shape[1],48),(1,48),(48,16),(1,16),(16,1),(1,1)]]
 m=[np.zeros_like(a) for a in W];v=[np.zeros_like(a) for a in W]
 t=0
 idx=np.where(~np.isin(g,[0,4,7,23,31,32]))[0]
 valid=np.where(np.isin(g,[0,4,7,23,31,32]))[0]
 def run(x):
  a,b,c,d,e,f=W
  h=np.maximum(x@a+b,0);k=np.maximum(h@c+d,0)
  return h,k,1/(1+np.exp(-np.clip(k@e+f,-50,50)))
 for epoch in range(14):
  ix=rng.permutation(idx)
  for start in range(0,len(ix),512):
   j=ix[start:start+512];xx=x[j]
   h,k,prob=run(xx); dz=(prob-y[j])/len(j)
   dk=(dz@W[4].T)*(k>0); dh=(dk@W[2].T)*(h>0)
   t+=1
   for i,grad in enumerate([xx.T@dh,dh.sum(0),h.T@dk,dk.sum(0),k.T@dz,dz.sum(0)]):
    m[i]*=.9;m[i]+=.1*grad;v[i]*=.999;v[i]+=.001*grad**2
    W[i]-=(.002 if epoch<10 else .0006)*(1-.999**t)**.5/(1-.9**t)*m[i]/(np.sqrt(v[i])+1e-8)
  if epoch in (0,6,13):
   yhat=run(x[valid])[2]
   print(seed,epoch,np.mean((yhat>.5)!=y[valid]),time.ctime(),flush=True)
 np.savez('dot_%d.npz'%seed,*W)
if __name__=='__main__':
 x,y,g=load()
 for s in (42,123,2026):train(x,y,g,s)
