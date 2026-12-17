"""Recalcula la ablación a partir de recuentos, sin imágenes o transcripciones."""
from pathlib import Path
from statistics import mean,quantiles
from random import Random
from math import isclose
import csv,json,sys

def save(file,rows):
    with file.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def check(path):
    data={}
    with (path/'por_foto.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            h=r['sha256_foto']
            k=(r['modo'],r['semillas'])
            assert h not in data.setdefault(k,{})
            for name in ['celdas','ediciones','leidas','omisiones','sustituciones','inserciones','dentro_5']:
                r[name]=int(r[name])
            assert r['celdas']>0 and r['ediciones']==r['omisiones']+r['sustituciones']+r['inserciones']
            assert r['leidas']==r['celdas']-r['omisiones']+r['inserciones']
            assert r['dentro_5']==int(20*r['ediciones']<=r['celdas'])
            data[k][h]=r
    ensemble='42+123+2026'
    keys=sorted(data['general',ensemble])
    n=[data['general',ensemble][h]['celdas'] for h in keys]
    assert len(keys)==len(set(keys))==50 and sum(n)==13013 and len(data)==8
    rng=Random(42)
    # Las cuatro variantes y ambos modos se evalúan sobre los mismos índices.
    sample=[rng.choices(range(50),k=50) for j in range(10000)]
    totals=[sum(n[i] for i in pp) for pp in sample]
    def limits(values):
        q=quantiles(values,n=1000,method='inclusive')
        return q[24],q[974]
    levels=[]
    contrasts=[]
    for mode in ('general','doble-cara'):
        joint=data[mode,ensemble]
        for arm in ('42','123','2026',ensemble):
            group=data[mode,arm]
            assert sorted(group)==keys and [group[h]['celdas'] for h in keys]==n
            e=[group[h]['ediciones'] for h in keys]
            changes={c:sum(group[h][c] for h in keys) for c in ('omisiones','sustituciones','inserciones')}
            levels.append(dict(modo=mode,semillas=arm,paginas=len(n),celdas=sum(n),ediciones=sum(e),
                            cer_micro_pct=100*sum(e)/sum(n),cer_macro_pct=100*mean(a/b for a,b in zip(e,n)),
                            paginas_hasta_5=sum(group[h]['dentro_5'] for h in keys),**changes))
            if arm==ensemble:continue
            # Positivo = menos ediciones al combinar las tres semillas.
            d=[group[h]['ediciones']-joint[h]['ediciones'] for h in keys]
            z=[100*a/b for a,b in zip(d,n)]
            reps=[100*sum(d[i] for i in ix)/t for ix,t in zip(sample,totals)]
            macros=[sum(z[i] for i in ix)/50 for ix in sample]
            lo,hi=limits(reps); l2,h2=limits(macros)
            contrasts.append(dict(modo=mode,individual=arm,evitadas=sum(d),
                     reduccion_micro_pp=100*sum(d)/sum(n),ic95_inf=lo,ic95_sup=hi,
                     reduccion_macro_pp=mean(z),ic95_macro_inf=l2,ic95_macro_sup=h2,
                     mejoran=sum(a>0 for a in d),iguales=sum(a==0 for a in d),empeoran=sum(a<0 for a in d)))
    for a in contrasts:
        b,c=[r for r in levels if r['modo']==a['modo'] and r['semillas'] in (a['individual'],ensemble)]
        for col in ('micro','macro'):
            assert isclose(b['cer_'+col+'_pct']-c['cer_'+col+'_pct'],a['reduccion_'+col+'_pp'],abs_tol=1e-10)
    save(path/'resultados.csv',levels);save(path/'contrastes.csv',contrasts)
    for r in levels:print(r['modo'],r['semillas'],r['ediciones'],round(r['cer_micro_pct'],4),round(r['cer_macro_pct'],4),r['paginas_hasta_5'])
    for r in contrasts: print(r['modo'],r['individual'],r['evitadas'],*(round(r[k],4) for k in ('reduccion_micro_pp','ic95_inf','ic95_sup')))
if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
