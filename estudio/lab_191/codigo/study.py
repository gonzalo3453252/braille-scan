from exam import *
from det import *
from scipy.spatial import cKDTree
dev=[q for q in data if q['dataset_id']=='dsbi' and q['grupo']=='desarrollo']
def check():
 pairs=[]
 for i,q in enumerate(dev):
  pts,xx,yy=truth(q); p,f=features(gray(q),1 if q['side']=='recto' else -1)
  d,j=cKDTree(pts).query(p[:,:2]); dist,ix=cKDTree(p[:,:2]).query(pts)
  pos=d<=7
  print(i,q['page'],q['side'][0],len(pts),len(p),np.round(np.percentile(dist,[50,95,99,100]),1),sum(dist>7),np.round(np.percentile(p[pos,2],[1,5,50,95])),np.round(np.percentile(p[~pos,2],[80,95,99])),flush=True)
  np.savez('dev%d.npz'%i,p=p,f=f,d=d,pts=pts,x=xx,y=yy)
if __name__=='__main__':check()
