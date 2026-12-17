"""Extrae señales sin referencias, únicamente de la lista local de ajuste de 48 fotos."""
from pathlib import Path
import hashlib, math, json, csv, sys, ast, argparse, time
from dataclasses import dataclass,replace
import numpy as np
import cv2
from PIL import Image
import onnxruntime as ort
import torch
from torch import nn
import torch.nn.functional as F
H=Path(__file__).resolve().parent
def hashfile(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()
def code(s):
    return hashlib.sha256(('angelina|'+s).encode('utf8')).hexdigest()[:20]
def inputs(repo,root,adjust):
    # Identificadores del inventario seudonimizado previamente verificado.
    assert hashlib.sha256(adjust.read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='3a95d9751212bb35bfee4b9d1bc1dd6947dba4f09d7086fce52ea00160cfda23'
    with adjust.open(encoding='utf-8-sig') as h:
        keys=[(r['grupo'],r['archivo']) for r in csv.DictReader(h) if r['particion']=='val']
    assert len(keys)==len(set(keys))==48 and len(set(a for a,b in keys))==25
    paths={}
    for typ in ('books','handwritten'):
        sub=root/typ
        for f in sub.rglob('*'):
            if f.suffix.lower() not in {'.jpg','.jpeg','.png'}:continue
            gr=f.relative_to(sub).parts[0] if typ=='books' else f.stem.removesuffix('.labeled')
            k=code(typ+'/'+gr),code(f.name)
            if k in keys:
                assert k not in paths and f.resolve().is_relative_to(sub.resolve())
                paths[k]=f
    assert set(keys)==set(paths)
    return [(k,paths[k]) for k in keys]
def load(repo):
    # Usar exclusivamente las definiciones publicadas verificadas por huella.
    nb=next((repo/'estudio/cuadernos').glob('10_*.ipynb'))
    assert hashlib.sha256(nb.read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='da3f6c1a902d530b16e1564ea66963b29551888d2f2cee693a2dd362b137ab27'
    keep=set('Caja recortar_caja braille ejes_mosaico mosaicos parche_celda ClasificadorCeldas calcular_iou suprimir_solapadas probabilidades_puntos pendiente_lineas ordenar_lineas reconstruir secuencia'.split())
    nodes=[]
    for i,cell in enumerate(json.loads(nb.read_text('utf8'))['cells']):
        if i not in (6,9,10):continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in keep:nodes.append(node)
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('TAM_CELDA','MARGEN_CELDA'):nodes.append(node)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(nb),'exec'),globals())
    assert globals().keys()>=keep
    root=repo/'estudio/modelos/estudio/V3_E6_Aumentos_Controlados_seed42'
    assert hashfile(root/'detector.onnx')=='3c242e1115d71c6b84757dbd6c2c3e3538b0c85d6135d8f2c319ea0de3c81e36'
    assert hashfile(root/'patrones.pt')=='0addd4b2176e457e06edb9154e86b64c46c5b80b17889c54c30cec0735d14942'
    so=ort.SessionOptions();so.intra_op_num_threads=3;so.inter_op_num_threads=1
    so.add_session_config_entry('session.intra_op.allow_spinning','0')
    det=ort.InferenceSession(str(root/'detector.onnx'),so,providers=['CPUExecutionProvider'])
    torch.set_num_threads(2);cv2.setNumThreads(1)
    cl=ClasificadorCeldas()
    cl.load_state_dict(torch.load(root/'patrones.pt',map_location='cpu',weights_only=True));cl.eval()
    return det,cl
def lev(a,b):
    if len(b)>len(a):a,b=b,a
    row=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        nxt=[i]
        for j,v in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(c!=v)))
        row=nxt
    return row[-1]
def detect(im,det,cut):
    out=[]
    rgb=np.asarray(im)
    for left,top,end,bot in mosaicos(*im.size,768,.25):
        arr=rgb[top:bot,left:end]
        scale=768/max(arr.shape[:2])
        w,h=round(arr.shape[1]*scale),round(arr.shape[0]*scale)
        ox,oy=(768-w)//2,(768-h)//2
        if (w,h)!=(768,768) or scale!=1:
            patch=np.full((768,768,3),114,np.uint8)
            patch[oy:oy+h,ox:ox+w]=cv2.resize(arr,(w,h))
        else:patch=arr
        tensor=np.ascontiguousarray(patch.transpose(2,0,1)[None],np.float32)/255
        z=det.run(None,{'images':tensor})[0][0].T
        z=z[z[:,4]>cut]
        if not len(z):continue
        boxes=z[:,:4].copy()
        boxes[:,:2]-=boxes[:,2:]*.5
        idx=np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(),z[:,4].tolist(),cut,.45),int).reshape(-1)
        for j in idx[:1500]:
            a,b,c,d=map(float,boxes[j])
            x=left+(a-ox)/scale;y=top+(b-oy)/scale
            box=recortar_caja(Caja(x,y,x+c/scale,y+d/scale,None,float(z[j,4])),*im.size)
            if box:out.append(box)
    return suprimir_solapadas(out)
def read(im,det,cl,cut):
    bb=detect(im,det,cut)
    if not bb:return [],np.empty(0)
    gry=im.convert('L')
    x=torch.from_numpy(np.stack([parche_celda(gry,c) for c in bb])).unsqueeze(1)
    q=probabilidades_puntos(cl,x,'cpu').astype(float)
    z=(q>=.5).astype(int)@(1<<np.arange(6))
    return [replace(c,patron=int(p) or None) for c,p in zip(bb,z)],1-np.maximum(q,1-q).prod(1)
def extract(im,det,cl):
    cells,u=read(im,det,cl,.35)
    def seq(t):return secuencia([b for b in cells if b.confianza>t],im.width)
    ref=seq(.60)
    uu=[s for s,b in zip(u,cells) if b.confianza>.60]
    def delta(other):return lev(ref,other)/max(1,len(ref),len(other))
    changes=[delta(seq(t)) for t in (.35,.80)]
    for sc in (.90,1.10):
        view=im.resize(tuple(round(n*sc) for n in im.size),Image.Resampling.BILINEAR)
        boxes,_=read(view,det,cl,.60)
        changes.append(delta(secuencia(boxes,view.width)))
    return dict(inestabilidad=float(np.mean(changes)),ambiguedad=float(np.mean(uu)) if uu else 1.,
                baja=changes[0],alta=changes[1],escala90=changes[2],escala110=changes[3],cajas=len(uu))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('No usar -O')
    parser=argparse.ArgumentParser()
    for key in ('repo','angelina','ajuste','salida'):parser.add_argument(key,type=Path)
    args=parser.parse_args()
    files=inputs(args.repo,args.angelina,args.ajuste)
    det,cl=load(args.repo)
    start=time.time()
    print('Lista de ajuste verificada. Páginas:',len(files),flush=True)
    with args.salida.open('w',encoding='utf8',newline='') as h:
        for i,((group,ident),path) in enumerate(files):
            with Image.open(path) as photo:im=photo.convert('RGB')
            row=dict(grupo=group,archivo=ident,**extract(im,det,cl))
            if not i:wr=csv.DictWriter(h,fieldnames=list(row),lineterminator='\n');wr.writeheader()
            wr.writerow(row);h.flush()
            if i==0 or not (i+1)%6:print(i+1,'de 48',round(time.time()-start,1),'s',flush=True)

