"""Separación local de relieve y fondo sin cargar ni guardar pesos."""
import numpy as np
from det import axes,nearest,features,normalize
def discriminar(f,high,low):
    # Discriminante regularizado estimado en la propia imagen
    if np.sum(high)<7 or np.sum(low)<5:return high.astype('f')
    x=f[high];y=f[low];a=x.mean(0);b=y.mean(0)
    x=x-a;y=y-b
    cov=x.T@x/len(x)+y.T@y/len(y)
    cov.flat[::cov.shape[0]+1]+=.85
    d=a-b
    w=np.linalg.solve(cov,d)
    return (f-b)@w/max(d@w,.01)
def grade(p,pat):
    if len(p)<4:return
    a=p[:,2]
    def width(k):return (pat[:,6-k,5:8]-pat[:,6+k,5:8]).mean(1)
    f=normalize(pat)
    outer=.6*width(4)+.4*width(5)
    bilateral=np.minimum(pat[:,2:6,5:8].mean(2).max(1),-pat[:,7:11,5:8].mean(2).min(1))
    shape=.58*width(2)+.42*width(1)-.64*np.maximum(0,outer)
    high=(bilateral>11)&(shape>20)&(a<75)&(a>18)
    low=(shape<6)|(bilateral<5)|(a>90)
    # Tres submuestras de los extremos del contraste. Todos los datos son del escaneo actual.
    seeds=(42,123,2026)
    zs=[]
    for seed in seeds:
        ok=np.random.default_rng(seed).random(len(f))<.85
        zs.append(discriminar(f,high&ok,low&ok))
    z=np.mean(zs,axis=0)
    z=np.minimum(z,.35+.60*np.clip((shape+2)/20,0,1))

    # Búsqueda de la red de puntos a partir de los máximos de contraste.
    x,y=p[:,:2].T
    w=np.clip((z-.25)*1.8,0,1)*np.clip((105-a)/30,0,1)
    keep=w>.40
    if keep.sum()<3:return
    xx=axes(x[keep],w[keep],2); yy=axes(y[keep],w[keep],3)
    if not len(xx) or not len(yy):return
    i=nearest(x,xx);j=nearest(y,yy)
    dist=np.maximum(np.abs(x-xx[i]),np.abs(y-yy[j]))
    return xx,yy,i,j,dist,z,a
def read(v,rad=8.7,threshold=.5):
    if v is None:return []
    xx,yy,i,j,dist,z,a=v
    ok=(dist<rad)&(z>threshold)&(a<95)
    grid=np.zeros((len(yy)//3,len(xx)//2),np.int32)
    np.bitwise_or.at(grid,(j[ok]//3,i[ok]//2),1<<(j[ok]%3+3*(i[ok]%2)))
    return grid[grid>0].tolist()
def leer(a,cara):return read(grade(*features(a,1 if cara=='recto' else -1)))
