"""Comparación pareada de versiones en las mismas 50 fotos de desarrollo.
Uso: python etapas_general.py
Los intervalos describen la variación entre las fotos observadas. Las reglas
se seleccionaron en estas páginas. No es una evaluación prospectiva.
"""
from pathlib import Path
import csv
import random
from math import floor

base = Path(__file__).resolve().parent
def filas(f):
    with f.open(encoding='utf-8-sig', newline='') as h:
        return list(csv.DictReader(h))

def indexar(registros):
    dic = {r['sha256_foto']:r for r in registros}
    assert len(dic)==len(registros)==50
    return dic

def percentil(ordenados, q):
    indice = (len(ordenados)-1)*q
    j = floor(indice)
    return ordenados[j]+(indice-j)*(ordenados[j+1]-ordenados[j])

def calcular():
    idx = indexar(filas(base/'etapas_general_50.csv'))
    sem = indexar(filas(base/'semillas_50.csv'))
    apk = indexar([r for r in filas(base.parent/'resultados'/'cer_android_1.9_por_imagen.csv')
                   if r['grupo']=='real' and r['perfil']=='general'])
    assert set(idx)==set(sem)==set(apk)
    for k,r in idx.items():
        assert int(r['referencia'])==int(sem[k]['referencia'])==int(apk[k]['referencia'])>0
        assert r['franjas']==sem[k]['general_conjunto_ediciones']==apk[k]['ediciones_python']
        assert r['android_19']==sem[k]['general_android_ediciones']==apk[k]['ediciones']
        for seed in ('42','123','2026'):
            assert r['variante_'+seed]==sem[k]['general_'+seed+'_ediciones']
    orden = sorted(idx)
    def col(c):
        return [int(idx[k][c]) for k in orden]
    n = col('referencia')
    total = sum(n)
    assert total==13013 and sum(col('E6_42'))==2690 and sum(col('android_19'))==969
    rng = random.Random(42)
    muestras = [rng.choices(range(len(n)),k=len(n)) for _ in range(10000)]
    den = [sum(n[i] for i in ix) for ix in muestras]
    etapas = ['E6_42','relectura','vistas','geometria','rescate','regiones','revision','franjas','android_19']
    pares = [(None,etapas[0])]+list(zip(etapas,etapas[1:]))
    pares += [('E6_42','android_19')]+[('variante_'+s,'franjas') for s in ('42','123','2026')]
    for ant,pos in pares:
        y = col(pos)
        out = dict(antes=ant or 'inicio',despues=pos,ediciones=sum(y),micro=100*sum(y)/total,
                   macro=100*sum(v/m for v,m in zip(y,n))/len(n))
        if ant:
            d = [b-a for a,b in zip(col(ant),y)]
            replicas = sorted(100*sum(d[i] for i in ix)/m for ix,m in zip(muestras,den))
            out.update(delta_ed=sum(d),delta_pp=100*sum(d)/total,
                       p025=percentil(replicas,.025),p975=percentil(replicas,.975),
                       mejor=sum(v<0 for v in d),igual=d.count(0),peor=sum(v>0 for v in d))
        yield out

if __name__=='__main__':
    tabla=list(calcular())
    print(','.join(tabla[-1].keys()))
    for fila in tabla:
        print(','.join(f'{v:.5f}' if isinstance(v,float) else str(v)
                       for v in fila.values())+','*(len(tabla[-1])-len(fila)))
