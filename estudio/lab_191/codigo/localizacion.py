"""Diagnóstico geométrico de las propuestas. Se calcula fuera de la APK."""
from metrics import *
from scanner19 import det,ib
import scanner19,numpy as np
from PIL import Image, ImageOps
import cv2
def ref_boxes(q):
 p=Path(q['path'])
 if q['dataset_id']=='ibero':
  k,*co=map(float,(p.parent.parent/'labels'/p.with_suffix('.txt').name).read_text().split())
  if len(co)>4:
   pts=np.array(co).reshape(-1,2)
   return np.r_[pts.min(0),pts.max(0)].reshape(1,4)*640
  x,y,w,h=co
  return np.array([[x-w/2,y-h/2,x+w/2,y+h/2]])*640
 rows=[l for l in p.with_suffix('.txt').read_text().splitlines() if l.strip()]
 x,y=[np.fromstring(l.replace(',',' '),sep=' ') for l in rows[1:3]]
 m=max(1,np.median(np.diff(y))*.25)
 boxes=[]
 for ln in rows[3:]:
  r,c,*bits=map(int,ln.replace(',',' ').split())
  if sum(bits):
   boxes.append([x[2*c-2]-m,y[3*r-3]-m,x[2*c-1]+m,y[3*r-1]+m])
 b=np.array(boxes)
 return np.minimum(np.maximum(0,b),list(q['dims'])*2)
def read_boxes(a,side):
 if side=='celda':
  boxes=[]
  for seed in scanner19.SEEDS:
   params=scanner19.params[str(seed)]
   pts,s=ib.candidates(a,params)
   c=ib.solve(pts,s,params,bank=scanner19.bank)
   if not c:continue
   points=pts[:int(c).bit_count()]
   if not len(points):continue
   # Ventana que rodea los centros de los puntos de la celda
   # y cubre la extensión del realce. Unos 0,09 del ancho por extremo.
   boxes.append(np.r_[points.min(0)-14,points.max(0)+14]*4+1.5)
  return np.clip(np.median(boxes,0).reshape(-1,4),0,640) if boxes else np.empty((0,4))
 peaks,patches=det.features(a,1 if side=='recto' else -1)
 feat=det.normalize(patches)
 preds=np.mean([det.predict(feat,ws) for ws in scanner19.weights.values()],axis=0)
 res=det.readgrid(peaks,preds,.18,True)
 if not res:return np.empty((0,4))
 grid,x,y,_=res;rows,cols=np.nonzero(grid)
 m=max(1,np.median(np.diff(y))*.25)
 b=np.column_stack([x[2*cols]-m,y[3*rows]-m,x[2*cols+1]+m,y[3*rows+2]+m])
 return np.minimum(np.maximum(0,b),list(a.shape[::-1])*2)
def matches(ref,pred):
 # El orden de lectura desempata las propuestas con la misma confianza.
 if not len(pred):return 0
 area=np.prod(ref[:,2:]-ref[:,:2],1)
 tp=0
 for b in pred:
  overlap=np.maximum(0,np.minimum(ref[:,2:],b[2:])-np.maximum(ref[:,:2],b[:2]))
  inter=overlap[:,0]*overlap[:,1]
  iou=inter/(area+np.prod(b[2:]-b[:2])-inter)
  j=iou.argmax()
  if iou[j]>=.5:
   area[j]=np.inf
   tp+=1
 return tp
if __name__=='__main__':
 scanner19.prepare(wd)
 rows=[]
 for h,q in meta.items():
  with Image.open(q['path']) as im:a=np.asarray(ImageOps.exif_transpose(im).convert('L'))
  # Las referencias solo se consultan tras generar la propuesta.
  boxes=read_boxes(a,q['side'])
  ref=ref_boxes(q)
  assert len(ref)==q['n_patrones']
  rows.append(dict(sha256=h,corpus=q['dataset_id'],grupo=q['grupo'],cara=q['side'],ref=len(ref),propuestas=len(boxes),tp=matches(ref,boxes)))
 write(wd/'localizacion.csv',rows)
 for n in ['dsbi','ibero']:
  for g in ['total','reserva']:
   u=[r for r in rows if r['corpus']==n and g in ('total',r['grupo'])]
   print(n,g,sum(r['tp'] for r in u),sum(r['ref'] for r in u))
