"""Experimental optical routes for isolated Latin cells and deskewed duplex scans."""
from pathlib import Path
from collections import Counter
import hashlib, json
import cv2
from PIL import Image,ImageOps
import numpy as np
import ib,det
SEEDS=(42,123,2026)
def prepare(folder):
 global weights,params,bank
 weights=det.loadmodels(Path(folder))
 config=json.loads((Path(folder)/'calib.json').read_text('utf8'))
 params=config['params']
 bank=ib.library([(c,c) for c in ib.letters]+config['extra'])
def scan(a,face):
 # Both outputs use the geometry of the scan from left to right.
 p,patches=det.features(a,1 if face=='frente' else -1)
 if not len(p):
  return {k:[]for k in ('42','123','2026','tres')}
 feat=det.normalize(patches)
 proba={str(s):det.predict(feat,weights[s]) for s in SEEDS}
 proba['tres']=np.mean(list(proba.values()),axis=0)
 return {k:det.readgrid(p,d,.18) for k,d in proba.items()}
def isolate(a):
 out={'celda':{},'canonico':{}}
 for s in SEEDS:
  pars=params[str(s)]
  p,v=ib.candidates(a,pars)
  for k,lib in [('celda',bank),('canonico',ib.sets)]:
   u=ib.solve(p,v,pars,bank=lib)
   out[k][str(s)]=[int(u)] if u else []
 for k in out:
  winner=Counter(t[0] if t else 0 for t in out[k].values()).most_common(1)[0][0]
  out[k]['tres']=[winner] if winner else []
 return out
def read(a,profile):
 if profile=='celda':return isolate(a)
 if profile=='escaner':return {f:scan(a,f) for f in ('frente','reverso')}
 raise ValueError('perfil de captura')
def readfile(path,profile):
 with Image.open(path) as im:a=np.asarray(ImageOps.exif_transpose(im).convert('L'))
 return read(a,profile)
