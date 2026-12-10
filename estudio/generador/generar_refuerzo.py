"""Capturas sintéticas con texto reservado, cajas y cuadriláteros transformados."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter, map_coordinates

from generar import comprobar_transcripcion, homografia, proyectar, referencia, saltos

W,H=864,1024
SPLITS={"entrenamiento":638425,"ajuste":790601,"prueba":9586103}
FAMILIAS=("difusa","luz_debil","oblicua","curvada","desenfoque","pantalla","fragmento","doble_cara")
# Magnitud máxima de perspectiva, curvatura, desenfoque, intensidad de iluminación.
ESCENAS={
    "difusa":(.06,0.,(.35,.9),(.78,1.25)),
    "luz_debil":(.105,5.,(.45,1.55),(.23,.66)),
    "oblicua":(.17,7.,(.40,1.26),(.54,1.14)),
    "curvada":(.09,24.,(.3,1.1),(.62,1.15)),
    "desenfoque":(.07,4.,(1.35,2.65),(.72,1.10)),
    "pantalla":(.12,7.,(.55,1.60),(.42,1.16)),
    "fragmento":(.07,5.,(.3,1.3),(.59,1.21)),
    "doble_cara":(.09,7.,(.45,1.2),(.64,1.17)),
}
BASE=None

def canon(t):
    return " ".join(unicodedata.normalize("NFC",t).casefold().split())

def celdas_y_puntos(texto, familia, rng):
    columnas=int(rng.integers(22,31))
    while True:
        try:
            lineas=saltos(texto,columnas)
            break
        except ValueError:
            if columnas>=33: raise
            columnas+=1
    if familia=="fragmento" and len(lineas)>4:
        n=int(rng.integers(2, min(7,len(lineas))+1))
        i=int(rng.integers(0,len(lineas)-n+1))
        lineas=lineas[i:i+n]
    margen=float(rng.uniform(36,83))
    paso=min(float(rng.uniform(23,34)),(W-2*margen-36)/columnas)
    dx=paso*rng.uniform(.36,.44)
    dy=dx*rng.uniform(.91,1.13)
    r=min(dx,dy)*rng.uniform(.27,.43)
    reng=min(rng.uniform(3.95,5.1)*dy,(H-150)/(len(lineas)+1))
    inicio=max(44,(H-len(lineas)*reng)*rng.uniform(.14,.42))
    if familia=="fragmento":
        factor=float(rng.uniform(1.23,1.87))
        maxcol=max(10,int((W-2*margen-35)/(paso*factor)))
        if maxcol<columnas:
            primero=int(rng.integers(0,max(1,columnas-maxcol+1)))
            lineas=[q[primero:primero+maxcol] for q in lineas]
        paso,dx,dy,r,reng=[t*factor for t in (paso,dx,dy,r,reng)]
    celdas=[]; puntos=[]
    for f,linea in enumerate(lineas,1):
        yy=inicio+(f-1)*reng+rng.uniform(-1.2,1.2)
        sangria=float(rng.uniform(-2.,2.))
        for col,c in enumerate(linea,1):
            b=ord(c)-0x2800
            if not 1<=b<=63: continue
            xx=margen+(col-1)*paso+sangria
            pad=.6*min(dx,dy)
            quad=[[xx-pad,yy-pad],[xx+dx+pad,yy-pad],[xx+dx+pad,yy+2*dy+pad],
                  [xx-pad,yy+2*dy+pad]]
            celdas.append(dict(renglon=f,columna=col,patron=b,cuadro=quad))
            for k in range(6):
                if b & (1<<k):
                    puntos.append((xx+(k//3)*dx+rng.uniform(-.6,.6), yy+(k%3)*dy+rng.uniform(-.6,.6),
                                   r*rng.uniform(.82,1.17)))
    return celdas,puntos

def relieve_superficie(puntos,rng):
    superficie=np.zeros((H,W),dtype=np.float32)
    for x,y,r in puntos:
        a=max(0,int(x-1.8*r)); b=min(W,int(x+1.8*r+2))
        c=max(0,int(y-1.8*r)); d=min(H,int(y+1.8*r+2))
        q=((np.arange(a,b)[None,:]-x)/(1.32*r))**2+((np.arange(c,d)[:,None]-y)/(1.14*r))**2
        superficie[c:d,a:b]+=r*.8*np.maximum(1-q,0)**1.65
    superficie=gaussian_filter(superficie,.72)
    gy,gx=np.gradient(superficie)
    phi=rng.uniform(0,2*np.pi)
    altura=rng.uniform(.32,.85)
    normal=(altura+gx*np.cos(phi)+gy*np.sin(phi))/np.sqrt(1.+gx*gx+gy*gy)
    difusa=75*(np.maximum(normal,0)-altura)
    especular=rng.uniform(4,24)*np.maximum(0,normal-.56)**1.7
    return difusa+especular

def relieve_lobulos(puntos,rng):
    """Segundo modelo óptico. Solapa sombras y reflejos elípticos de borde redondeado."""
    luz=np.zeros((H,W),dtype=np.float32)
    ang=rng.uniform(0,2*np.pi)
    ex,ey=np.cos(ang),np.sin(ang)
    for x,y,r in puntos:
        a=max(0,int(x-3*r)); b=min(W,int(x+3*r+2))
        c=max(0,int(y-3*r)); d=min(H,int(y+3*r+2))
        dx=(np.arange(a,b)[None,:]-x)/r
        dy=(np.arange(c,d)[:,None]-y)/r
        u=dx*ex+dy*ey; v=-dx*ey+dy*ex
        centro=np.exp(-((u+.30)**2/.64+v*v/1.12)*1.6)
        sombra=np.exp(-((u-.62)**2/.87+v*v/1.23)*1.5)
        borde=np.exp(-((u*u+v*v)**.5-1.00)**2/.19)
        luz[c:d,a:b]+=rng.uniform(22,42)*centro-rng.uniform(28,52)*sombra-3*borde
    return luz

def relieve_anular(puntos,rng):
    """Modelo óptico reservado. Destello estrecho y sombra suave en un borde anular."""
    luz=np.zeros((H,W),dtype=np.float32)
    ang=rng.uniform(0,2*np.pi)
    phi=np.array([np.cos(ang),np.sin(ang)])
    for px,py,r in puntos:
        a=max(0,int(px-3*r)); b=min(W,int(px+3*r+2))
        c=max(0,int(py-3*r)); d=min(H,int(py+3*r+2))
        dx=(np.arange(a,b)[None,:]-px)/(r*rng.uniform(.91,1.1))
        dy=(np.arange(c,d)[:,None]-py)/(r*rng.uniform(.86,1.17))
        radio=np.sqrt(dx**2+dy**2)
        coseno=(dx*phi[0]+dy*phi[1])/np.maximum(.12,radio)
        halo=np.exp(-((radio-.84)/.38)**2)
        sombra=np.exp(-((radio-1.09)/.50)**2)
        casco=np.exp(-(radio/.68)**4)
        luz[c:d,a:b]+=31*halo*np.maximum(0.,coseno)**1.66-43*sombra*np.maximum(0.,-coseno)**1.1+8*casco
    return gaussian_filter(luz,.37)

def escena(args):
    doc,text,familia,particion,i,louis,salida=args
    rng=np.random.default_rng(SPLITS[particion]+i*8293)
    es_neg=familia=="sin_braille"
    curso="difusa" if es_neg else familia
    perspect,curva,desenf,contraste=ESCENAS[curso]
    if es_neg:
        celdas,puntos=[],[]
    else:
        celdas,puntos=celdas_y_puntos(referencia(text,louis),curso,rng)
    op="lobulos" if particion=="prueba" or i%4==0 else "normales"
    if (particion=="prueba" and (i//8)%2==1) or (particion!="prueba" and i%3==2): op="anular"
    if particion=="prueba" and (i//8)%2==0: op="normales"
    render={"lobulos":relieve_lobulos,"normales":relieve_superficie,"anular":relieve_anular}[op]
    gr=render(puntos,rng) if puntos else np.zeros((H,W),dtype=np.float32)
    y,x=np.mgrid[0:H,0:W].astype(np.float32)
    if familia=="doble_cara":
        copia=gr[::-1,::-1]
        gr=gr-rng.uniform(.17,.46)*np.roll(copia,(int(rng.integers(9,28)),int(rng.integers(8,21))),axis=(0,1))
    textura=rng.normal(0,1,(H,W)).astype(np.float32)
    fibra=gaussian_filter(textura,(3.,.65))
    base=rng.uniform(160,233)+9*(x/W-.5)+rng.uniform(-37,31)*(y/H-.5)
    if familia in ("luz_debil","oblicua","curvada") or i%7==0:
        c=rng.uniform(.22,.78)
        sombra=rng.uniform(20,69)
        base-=sombra/(1+np.exp(-9*((x/W-c)+(y/H-.4)*rng.uniform(-.6,.7))))
    papel=base+gr*rng.uniform(*contraste)+rng.uniform(1.1,3.5)*textura+rng.uniform(2,9)*fibra
    if es_neg and i%4 in (0,2):
        textura_im=Image.fromarray(np.clip(papel,0,255).astype("uint8"))
        d=ImageDraw.Draw(textura_im)
        salto=int(rng.integers(13,31))
        for yi in range(106,840,salto):
            for xi in range(62,800,salto):
                if rng.uniform()<.62:
                    rp=int(rng.integers(1,5))
                    xj=xi+int(rng.integers(-6,7))
                    yj=yi+int(rng.integers(-6,7))
                    tono=int(rng.integers(95,184))
                    if particion=="prueba" and i%3==0:
                        d.line((xj-rp,yj-rp,xj+rp,yj+rp),fill=tono,width=2)
                    else:
                        d.ellipse((xj-rp,yj-rp,xj+rp,yj+rp),fill=tono)
        papel=np.asarray(textura_im,dtype=np.float32)
    if es_neg and i%7==0:
        rej=3*np.sin(x*.187-y*.077)+6*np.sin(y*.13)
        papel+=rej
    if es_neg and i%2:
        foto=Image.fromarray(np.clip(papel,0,255).astype("uint8"))
        p=ImageDraw.Draw(foto)
        for yy in range(109,610,47):
            p.text((92,yy),f"Nota {i}    Referencia {yy}     Registro de trabajo",fill=int(rng.integers(53,108)))
        papel=np.asarray(foto,dtype=np.float32)
    amp=rng.uniform(-curva,curva)
    def flex(ax):
        return amp*((ax-W*.5)/(W*.5))**2
    if abs(amp)>.1:
        papel=map_coordinates(papel,(y-flex(x),x),order=1,mode="nearest")
    esquinas=np.array([[0.,0.],[W,0.],[W,H],[0.,H]])
    centros=esquinas-np.array([W/2,H/2])
    theta=rng.uniform(-.055,.055) if curso!="oblicua" else rng.uniform(-.16,.16)
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    escala=rng.uniform(.72,.94) if curso in ("oblicua","pantalla") else rng.uniform(.86,1.02)
    destino=centros@rot.T*escala+np.array([W/2,H/2])
    destino+=rng.uniform(-1.,1.,(4,2))*[W*perspect,H*perspect]
    M=homografia(esquinas,destino)
    if celdas:
        todas=np.array([c["cuadro"] for c in celdas]).reshape(-1,2)
        todas[:,1]+=flex(todas[:,0])
        pre=proyectar(M,todas)
        bajo,alto=pre.min(0),pre.max(0)
        limites=np.array([W,H])
        f=min(1.,*((limites-40)/np.maximum(1.,alto-bajo)))
        delta=np.maximum(20-f*bajo,0)
        delta-=np.maximum(f*alto+delta-(limites-20),0)
        M=np.array([[f,0,delta[0]],[0,f,delta[1]],[0,0,1.]])@M
    inv=np.linalg.inv(M)
    inv/=inv[2,2]
    im=Image.fromarray(np.clip(papel,0,255).astype(np.uint8))
    fondo=int(rng.uniform(55,137))
    im=im.transform((W,H),Image.Transform.PERSPECTIVE,inv.ravel()[:8],Image.Resampling.BILINEAR,fillcolor=fondo)
    im=im.filter(ImageFilter.GaussianBlur(float(rng.uniform(*desenf))))
    gp=np.asarray(im,np.float32)
    if familia=="pantalla":
        gp=gp + rng.uniform(1.,8.)*np.sin(x*rng.uniform(.88,2.2)+y*rng.uniform(-.23,.31)) + 6*np.sin((x+y)*.028)
        if i%2: gp-=30*np.exp(-((x-W*.8)**2+(y-H*.23)**2)/(W*.22)**2)
    if familia=="luz_debil": gp=gp*.62+17+rng.normal(0.,2.3,(H,W))
    canales=np.clip(np.stack([gp*rng.uniform(.94,1.05)+rng.uniform(-5,6) for _ in range(3)],axis=2),0,255)
    im=Image.fromarray(canales.astype(np.uint8))
    an=[]
    for c in celdas:
        cuadro=np.array(c["cuadro"])
        cuadro[:,1]+=flex(cuadro[:,0])
        q=proyectar(M,cuadro)
        a,b=q.min(axis=0),q.max(axis=0)
        if np.any(a<3) or b[0]>=W-3 or b[1]>=H-3:
            raise ValueError(f"{doc}: celda en el borde del lienzo")
        an.append(dict(c,renglon=c["renglon"],cuadro=np.round(q,3).tolist(),caja=np.round([*a,*b],3).tolist()))
    ruta=Path("imagenes")/(doc+".jpg")
    im.save(salida/ruta,quality=int(rng.integers(36,66) if curso=="pantalla" else rng.integers(66,99)))
    return dict(documento=doc,archivo=ruta.as_posix(),particion=particion,condicion=familia,modelo_optico=op,refuerzo=True,
                ancho=W,alto=H,celdas=len(an),sha256=hashlib.sha256((salida/ruta).read_bytes()).hexdigest(),
                referencia_celdas="".join(chr(0x2800+c["patron"]) for c in an),anotaciones=an)

def generar(a):
    comprobar_transcripcion(a.louis)
    docs=json.loads(a.original.read_text())
    nuevos=[x for x in a.reserva.read_text().splitlines() if x.strip()]
    lecturas=[x for x in a.validacion.read_text().splitlines() if x.strip()]
    fuentes={canon(j["texto"]) for j in docs}
    assert len(set(map(canon,nuevos)))==len(nuevos)
    assert not fuentes.intersection(map(canon,nuevos)) and not set(map(canon,lecturas)).intersection(map(canon,nuevos))
    if a.particion=="prueba":
        textos=nuevos+[""]*12
    elif a.particion=="ajuste":
        textos=lecturas+[""]*12
    else:
        rng=np.random.default_rng(SPLITS["entrenamiento"])
        elegibles=[j["texto"] for j in docs if j["tema"] not in {"biblioteca","río","radio","cerámica"}]
        textos=[elegibles[i] for i in rng.choice(len(elegibles),a.entrenamiento,replace=False)]+[""]*84
    prefijo={"entrenamiento":"R-TR","ajuste":"R-VAL","prueba":"R-TEST"}[a.particion]
    args=[(f"S-{prefijo}-{i+1:04d}",t,FAMILIAS[i%len(FAMILIAS)] if t else "sin_braille",a.particion,i,a.louis,a.salida)
          for i,t in enumerate(textos)]
    (a.salida/"imagenes").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool, (a.salida/"referencias.jsonl").open("w",encoding="utf-8") as out:
        for i,fila in enumerate(pool.map(escena,args),1):
            out.write(json.dumps(fila,ensure_ascii=False,separators=(",",":"))+"\n")
            if i%30==0: print(a.particion,i,len(args),flush=True)
    verif=[json.loads(l) for l in (a.salida/"referencias.jsonl").open()]
    assert len(verif)==len({x["sha256"] for x in verif})==len(textos)
    (a.salida/"textos.json").write_text(json.dumps({r[0]:r[1] for r in args},ensure_ascii=False,indent=2)+"\n")
    print(a.particion,len(verif),sum(f["celdas"] for f in verif),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--reserva",type=Path,required=True)
    p.add_argument("--validacion",type=Path,required=True)
    p.add_argument("--salida",type=Path,required=True)
    p.add_argument("--louis",required=True)
    p.add_argument("--particion",choices=tuple(SPLITS),required=True)
    p.add_argument("--entrenamiento",type=int,default=360)
    p.add_argument("--workers",type=int,default=6)
    generar(p.parse_args())
