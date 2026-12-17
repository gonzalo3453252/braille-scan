"""Compara predicciones cerradas sin ajustar ni seleccionar modelos."""
from pathlib import Path
import json, csv, argparse,hashlib
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from evaluar import aurc,savecsv,sha
from puntuar import probabilidad
def compare(pages,original,applied,coeff,learn,result):
    assert sha(coeff)=='a8aee61604730e5770b63aeefa8eac33560182262ff901c0ef3e223d4c8eecc6'
    t,b,p,v=[pd.read_csv(f) for f in [pages,original,applied,learn]]
    assert len(t)==len(p)==len(b)==50 and set(t.particion)=={'test'}
    assert len(v)==48 and set(v.particion)=={'val'}
    assert set(t.archivo).isdisjoint(v.archivo) and set(t.grupo).isdisjoint(v.grupo)
    d=t.merge(p,on=['grupo','archivo'],validate='one_to_one').merge(b,on='archivo',validate='one_to_one')
    assert len(d)==50 and d.grupo.nunique()==50
    cfg=json.loads(coeff.read_text(encoding='utf8'))
    assert np.max(np.abs(d.riesgo.to_numpy()-np.array([probabilidad(cfg,x) for x in d.to_dict('records')])))<1e-12
    y=(100*d.distancia_celdas>5*d.celdas_referencia).to_numpy().astype(int)
    assert y.sum()==33 and np.array_equal(y,d.evento.to_numpy())
    cer=d.CER_celdas.to_numpy()
    assert np.allclose(d.CER,cer)
    choices=['Combinada','Confianza','riesgo']
    rng=np.random.default_rng(42)
    weights=rng.multinomial(50,[1./50]*50,size=10000).astype(float)
    wp,wn=weights[:,y==1],weights[:,y==0]
    den=wp.sum(1)*wn.sum(1)
    valid=den>0
    rows=[]
    for m in choices:
        z=d[m].to_numpy()
        roc=roc_auc_score(y,z)
        diff=z[y==1,None]-z[None,y==0]
        samples=(((wp@((diff>0)+.5*(diff==0)))*wn).sum(1)[valid])/den[valid]
        lo,hi=np.percentile(samples,[2.5,97.5])
        e=(z-y)**2
        if m==choices[0]:
            old=roc; raw=samples; base=e
        ld,hd=np.percentile(samples-raw,[2.5,97.5])
        lb,hb=np.percentile((weights@(e-base))/50,[2.5,97.5])
        ix=np.argsort(z,kind='stable')[:25]
        rows.append(dict(metodo=m if m!='riesgo' else cfg['nombre'],AUROC=roc,inf=lo,sup=hi,dif_AUROC=roc-old,dif_inf=ld,dif_sup=hd,
                        Brier=e.mean(),dif_Brier=(e-base).mean(),dif_Brier_inf=lb,dif_Brier_sup=hb,AURC=aurc(cer,z),
                        superan_5_entre_25=y[ix].sum(),CER_macro_25=100*cer[ix].mean()))
    savecsv(rows,result/'historico.csv')
    savecsv(d[['grupo','archivo','evento','CER_celdas','Combinada','Confianza','riesgo']].rename(columns={'riesgo':cfg['nombre']}),result/'comparacion_50.csv')
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    delta=d.cajas-np.rint(np.expm1(d.log_cajas))
    print('Coincidencia de conteos',int((delta==0).sum()),'de 50. Rango de diferencias:',int(delta.min()),int(delta.max()))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Usar sin -O')
    a=argparse.ArgumentParser()
    for n in ['prueba','anteriores','aplicacion','modelo','ajuste','salida']:a.add_argument(n,type=Path)
    args=a.parse_args()
    compare(args.prueba,args.anteriores,args.aplicacion,args.modelo,args.ajuste,args.salida)
