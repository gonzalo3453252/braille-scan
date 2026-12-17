import cv2,numpy as np
# Celdas del alfabeto latino de seis puntos, incluida la ñ.
letters=[1,3,9,25,17,11,27,19,10,26,5,7,13,29,21,15,31,23,14,30,37,39,58,45,61,53,59]
def pattern(mask):
 return np.array([(j//3,j%3) for j in range(6) if mask>>j &1],np.float32)
def variations(t):
 m=t-t.mean(0)
 return np.stack([m@np.array([[dx,k],[-k,dy]],'f') for dx in [12.,15.,18.,20.] for dy in [14.,17.,20.,23.,26.,29.] if 1.0<=dy/dx<=1.84 for k in [-1.6,0.,1.6]])
def library(pairs):
 return {count:(np.stack([variations(pattern(c)) for c,label in pairs if c.bit_count()==count]),np.array([label for c,label in pairs if c.bit_count()==count])) for count in range(1,6)}
sets=library([(c,c) for c in letters])
def candidates(a,params):
 r,sd,dy,th=params[:4]
 b=cv2.resize(a,(160,160),interpolation=cv2.INTER_AREA).astype('f')
 b=cv2.GaussianBlur(b,(0,0),sd)
 d=np.roll(b,-dy,0)-np.roll(b,dy,0)
 d[:dy,:]=d[-dy:,:]=0
 d[:,:6]=d[:,-6:]=0
 yy,xx=np.where((d==cv2.dilate(d,np.ones((13,13),np.uint8)))&(d>max(np.max(d)*.16,2)))
 p=np.stack([xx,yy],axis=1)
 scores=d[yy,xx]*(1-.38*np.clip((((xx-80)/70)**2+((yy-73)/78)**2),0,1.8))
 order=np.argsort(-scores)[:10]
 scores=scores[order]
 return p[order].astype('f'),scores/max(1.,scores[0]) if len(scores) else scores
def solve(p,s,params,debug=False,bank=None):
 if not len(p):return 0
 th=params[3]
 n=int(np.sum(s>=th))
 options=[]
 for count in range(max(1,min(n-1,5)),min(5,n+1,len(p))+1):
  pts=p[:count]
  pts=pts-pts.mean(0)
  vs,cls=(sets if bank is None else bank)[count]
  d2=((vs[:,:,:,None,:]-pts[None,None,None,:,:])**2).sum(axis=-1)
  spatial=(np.min(d2,axis=3).sum(2)+np.min(d2,axis=2).sum(2))/2
  cost=spatial.min(1)+155*(np.maximum(th-s[:count],0).sum()+np.maximum(s[count:]-th,0).sum())
  options.extend(zip(cost.tolist(),cls.tolist()))
 options.sort()
 if debug:return options[:3]
 return options[0][1]
def ibread(a,params):return solve(*candidates(a,params),params)
