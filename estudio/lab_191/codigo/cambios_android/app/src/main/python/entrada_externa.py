"""Lectura asistida de escaneos y de recortes de una celda. Solo se activa a petición."""
from pathlib import Path
from time import monotonic
import json,hashlib
import scanner19
from threading import Lock
from PIL import Image,ImageOps
import numpy as np

_guard=Lock()
_ready=False
def run(path,profile,folder):
    global _ready
    started=monotonic()
    with _guard:
        if not _ready:
            scanner19.prepare(folder)
            _ready=True
    try:
        with Image.open(path) as photo:
            pixels=np.asarray(ImageOps.exif_transpose(photo).convert("L"))
    except (OSError, ValueError, Image.DecompressionBombError):
        return json.dumps(dict(error='formato'))
    scan=profile in ('frente','reverso','banco_escaneo')
    grids={}
    if scan:
        sides=['frente','reverso'] if profile=='banco_escaneo' else [profile]
        pred={}
        for face in sides:
            pk,patches=scanner19.det.features(pixels,1 if face=="frente" else -1)
            if len(pk)<3:
                pred[face]={k:[] for k in ("42","123","2026","tres")}
                grids[face]=[]
                continue
            feat=scanner19.det.normalize(patches)
            pr={str(s):scanner19.det.predict(feat,scanner19.weights[s]) for s in scanner19.SEEDS}
            pr['tres']=np.mean(list(pr.values()),axis=0)
            pred[face]={k:scanner19.det.readgrid(pk,d,.18) for k,d in pr.items() if k!='tres'}
            info=scanner19.det.readgrid(pk,pr['tres'],.18,True)
            grid=info[0] if len(info) else np.empty((0,0),dtype='i')
            pred[face]['tres']=grid[grid>0].tolist()
            grids[face]=grid
    else:
        pred=scanner19.isolate(pixels)
    readings={}
    for name,outputs in pred.items():
        seq=outputs['tres']
        if scan:
            grid=grids[name]
            text='\n'.join(''.join(chr(0x2800+int(c)) for c in row).strip('\u2800') for row in grid if np.any(row))
            if [ord(c)-0x2800 for c in text if '\u2801'<=c<='\u283f']!=seq:
                text=''.join(chr(0x2800+c) for c in seq)
        else:
            text=''.join(chr(0x2800+c) for c in seq)
        disagree=any(v!=seq for v in outputs.values())
        readings[name]=dict(braille=text,celdas=len(seq),revisar=bool(disagree or (name=='celda' and seq!=pred['canonico']['tres'])))
    return json.dumps(dict(motor="191-experimental",sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            semillas=list(scanner19.SEEDS),segundos=round(monotonic()-started,4),lecturas=readings,pred=pred),ensure_ascii=False)
