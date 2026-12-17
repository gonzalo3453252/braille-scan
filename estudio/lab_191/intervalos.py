"""Remuestreo pareado del CER micro. NumPy 2.5.5, semilla 20261217."""
from verificar import load,collect
from collections import defaultdict
import numpy as np
def intervalos(g,m):
    cases=[r for r in load('asignacion') if r['subconjunto']==g]
    blocks=defaultdict(list)
    for r in cases:blocks[r['bloque']].append(r['sha256'])
    a={r['sha256']:r for r in load('historicos') if r['modo']=='Combinado ajustado' and r['semilla']=='42'}
    b={r['sha256']:r for r in load('nuevo1_casos')if r['modo']==m and r['semilla']=='tres'}
    groups=[[sum(int(a[h]['n']) for h in u),sum(int(a[h]['d']) for h in u),sum(int(b[h]['d']) for h in u)] for u in blocks.values()]
    rng=np.random.default_rng(20261217)
    picks=rng.integers(0,len(groups),(10000,len(groups)))
    n,d0,d1=np.asarray(groups)[picks].sum(axis=1).T
    return len(groups),*np.quantile(100*d1/n,[.025,.975]),*np.quantile(100*(d0-d1)/n,[.025,.975])
if __name__=='__main__':
    for r in load('comparacion'):
        if r['semilla']!='tres' or r['motor']!='1.9.1 Lab':continue
        g=r['subconjunto']; m=r['modo']
        v=intervalos(g,m)
        raw=[float(r[k])for k in ['grupos','cer_inf','cer_sup','reduccion_inf','reduccion_sup']]
        assert np.allclose(v,raw,atol=1e-7,rtol=0)
        print(g,m,'bloques e intervalos',np.round(v,4))
