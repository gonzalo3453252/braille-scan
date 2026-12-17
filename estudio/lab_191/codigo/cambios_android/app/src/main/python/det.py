import cv2,numpy as np
cv2.setNumThreads(1)
def response(a,sign):
 im=cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA).astype('f')
 b=cv2.GaussianBlur(im,(7,7),1.1)
 # vertical contrast plus local balance
 diff=(np.roll(b,2,0)-np.roll(b,-2,0))*sign
 low=np.minimum(np.roll(b,2,0),np.roll(b,-2,0))
 high=np.maximum(np.roll(b,2,0),np.roll(b,-2,0))
 bg=cv2.blur(im,(15,15))
 bal=np.minimum(bg-low,high-bg)
 res=.52*diff+.96*bal
 res[:6]=res[-6:]=0
 res[:,:6]=res[:,-6:]=0
 y,x=np.where((res==cv2.dilate(res,np.ones((9,9),np.uint8)))&(res>6)&(diff>7))
 score=res[y,x]
 return im,x,y,score
def features(a,sign):
 im,x,y,s=response(a,sign)
 h,w=im.shape
 k=(x>=6)&(y>=6)&(x<w-6)&(y<h-6)
 x,y,s=x[k],y[k],s[k]
 patches=np.lib.stride_tricks.sliding_window_view(im,(13,13))[y-6,x-6]
 centered=(patches-np.median(patches,axis=(1,2))[:,None,None])*sign
 return np.stack((x*2+.5,y*2+.5,s),axis=1).astype('f'),centered

def normalize(f):
 m=f.reshape(len(f),169)
 return (m/np.maximum(np.sqrt(np.mean(m*m,axis=1,keepdims=True)),9)).clip(-3.2,3.2)
def predict(f,weights):
 a,b,c,d,e,z=weights
 h=np.maximum(f@a+b,0);k=np.maximum(h@c+d,0)
 return 1/(1+np.exp(-np.clip(k@e+z,-50,50))).ravel()
def loadmodels(path):
 result={}
 for s in (42,123,2026):
  with np.load(str(path/('dot_%d.npz'%s))) as z:result[s]=[z['arr_%d'%i] for i in range(6)]
 return result


def axes(vals,weights,k):
 n=int(np.max(vals))+100
 hist=np.bincount(np.rint(vals).astype('i'),weights,minlength=n)
 span=np.arange(-15,16)
 h=np.convolve(hist,np.exp(-.5*(span/3.3)**2),mode='same')
 lags=np.arange(45,57) if k==2 else np.arange(75,90)
 auto=np.array([h[:-i]@h[i:] for i in lags])
 pitch=int(lags[np.argmax(auto)])
 spacing=np.clip(round(pitch*(.42 if k==2 else .256)),19,23)
 j=np.arange(n)
 z=sum(np.roll(h,-i*spacing) for i in range(k))
 # Sólo inicios de grupo con evidencia de puntos
 cand=np.where((z==cv2.dilate(z[None,:],np.ones((1,7),np.uint8))[0]) & (z>0.35)&(j<n-68))[0]
 if not len(cand):return np.empty(0)
 strength=np.maximum(1,np.percentile(z[cand],80))
 gain=z[cand]-.05*strength
 best=np.zeros(len(cand))
 prev=np.full(len(cand),-1)
 for i in range(len(cand)):
  best[i]=gain[i]
  if i==0:continue
  d=cand[i]-cand[:i]
  delta=abs(d-np.maximum(1,np.rint(d/pitch))*pitch)
  cost=np.minimum(.38,.004*delta**2)*strength
  score=best[:i]-cost
  score[d<pitch*.81]=-1e6
  t=score.argmax()
  if score[t]>0:
   prev[i]=t
   best[i]+=score[t]
 t=np.argmax(best)
 result=[]
 while t!=-1:
  result.append(cand[t]); t=prev[t]
 centers=np.array(result[::-1])[:,None]+spacing*np.arange(k)[None,:]
 centers=centers.ravel().astype('f')
 for _ in range(2):
  ids=nearest(vals,centers)
  w=weights*np.maximum(0,1-((vals-centers[ids])/10.3)**2)
  centers=(np.bincount(ids,vals*w,minlength=len(centers))+centers*1.5)/(np.bincount(ids,w,minlength=len(centers))+1.5)
 return centers
def nearest(x,cs):
 return np.searchsorted((cs[1:]+cs[:-1])/2,x)
def readgrid(peaks,prob,th=.58,debug=False):
 good=prob>th
 if sum(good)<3:return []
 x,y,s=peaks[good].T
 w=prob[good]
 xs=axes(x,w,2);ys=axes(y,w,3)
 if not len(xs) or not len(ys):return []
 ii=nearest(x,xs);jj=nearest(y,ys)
 ok=(np.abs(x-xs[ii])<8.7)&(np.abs(y-ys[jj])<8.7)
 pp=np.zeros((len(ys)//3,len(xs)//2),dtype=np.int32)
 np.bitwise_or.at(pp,(jj[ok]//3,ii[ok]//2),1<<(jj[ok]%3+3*(ii[ok]%2)))
 if debug:return pp,xs,ys,ok
 return pp[pp>0].tolist()

