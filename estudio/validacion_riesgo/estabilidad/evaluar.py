"""Repite la validación interna sobre las 48 páginas de ajuste sin el conjunto de 50."""
from pathlib import Path
import argparse,hashlib,json,warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
from scipy.optimize import OptimizeWarning
from threadpoolctl import threadpool_limits
warnings.filterwarnings('ignore',message='Unknown solver options: iprint',category=OptimizeWarning)
HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def savecsv(df,path):
    pd.DataFrame(df).to_csv(path,encoding='utf-8-sig',index=False,float_format='%.15g',lineterminator='\n')
def savej(obj,path):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def model():
    return make_pipeline(StandardScaler(),LogisticRegression(C=1.,solver='lbfgs',max_iter=2000))
def nested(d,y,G,features):
    names=list(features)
    gr=np.unique(G)
    assert len(gr)==25 and len(y)==48
    oof=np.full((len(d),len(names)),np.nan)
    inner=np.zeros((len(gr),len(names)))
    for k,cols in enumerate(features.values()):
        X=d[cols].to_numpy()
        for i,u in enumerate(gr):
            a=G==u
            assert len(np.unique(y[~a]))==2
            oof[a,k]=model().fit(X[~a],y[~a]).predict_proba(X[a])[:,1]
            for j in range(i+1,len(gr)):
                b=G==gr[j]
                left=a|b
                assert len(np.unique(y[~left]))==2
                pred=model().fit(X[~left],y[~left]).predict_proba(X[left])[:,1]
                error=(pred-y[left])**2
                inner[i,k]+=error[b[left]].sum()
                inner[j,k]+=error[a[left]].sum()
    assert np.isfinite(oof).all()
    folds=[]
    out=np.full(len(y),np.nan)
    for i,u in enumerate(gr):
        mask=G==u
        means=inner[i]/(~mask).sum()
        j=int(means.argmin())
        out[mask]=oof[mask,j]
        folds.append(dict(grupo=u,n=mask.sum(),positivos=y[mask].sum(),elegida=names[j],**dict(zip(names,means))))
    assert np.isfinite(out).all()
    brier=((oof-y[:,None])**2).mean(0)
    return dict(zip(names,oof.T)),out,names[int(brier.argmin())],pd.DataFrame(folds)
def aurc(cer,p):
    order=p.argsort(kind='stable')
    v=p[order]
    start=np.r_[0,1+np.flatnonzero(np.diff(v))]
    count=np.diff(np.r_[start,len(v)])
    current=np.repeat(np.add.reduceat(cer[order],start)/count,count)
    return float(np.mean(np.cumsum(current)/np.arange(1,len(cer)+1)))
def evaluate(data,out):
    out.mkdir(exist_ok=True,parents=True)
    keys=['grupo','archivo']
    cfg=json.loads((HERE/'plan.json').read_text(encoding='utf8'))
    assert sha(data/'ajuste_48.csv')=='3a95d9751212bb35bfee4b9d1bc1dd6947dba4f09d7086fce52ea00160cfda23'
    d=pd.read_csv(data/'ajuste_48.csv')
    assert set(d.particion)=={'val'} and len(d)==48 and d.archivo.nunique()==48 and d.grupo.nunique()==25
    f=pd.read_csv(data/'visuales_48.csv')
    prev=pd.read_csv(data/'base_48.csv')
    assert len(f)==len(prev)==48
    d=d.merge(f,on=keys,how='left',validate='one_to_one')
    prev=d[keys].merge(prev,on=keys,how='left',validate='one_to_one')
    assert not d.isna().any().any() and not prev.isna().any().any()
    assert np.allclose(d[['baja','alta','escala90','escala110']].mean(axis=1),d.inestabilidad)
    counts=np.rint(np.expm1(d.log_cajas)).astype(int)
    print('Coincidencias en el número de cajas E6 frente al registro:',sum(counts==d.cajas),'de 48')
    y=(100*d.distancia_celdas>5*d.celdas_referencia).to_numpy().astype(int)
    cer=d.CER_celdas.to_numpy()
    groups=d.grupo.to_numpy()
    assert (prev.evento.to_numpy()==y).all() and y.sum()==12
    sets=cfg['alternativas']
    assert all(col in ('conf_media','conf_p10','fraccion_patron_vacio','inestabilidad','ambiguedad') for cs in sets.values() for col in cs)
    fixed,sel,win,folds=nested(d,y,groups,sets)
    assert np.allclose(fixed['Confianza'],prev.Confianza,rtol=0,atol=1e-9)
    assert abs(roc_auc_score(y,prev.anidada)-.560185185185185)<1e-10
    # Regla final por Brier fijada antes de comparar AUROC.
    final=model().fit(d[sets[win]],y)
    scaler,reg=final.steps[0][1],final.steps[1][1]
    prm=dict(nombre=win,columnas=sets[win],media=scaler.mean_.tolist(),escala=scaler.scale_.tolist(),
             coeficientes=reg.coef_[0].tolist(),intercepto=float(reg.intercept_[0]),
             clase='CER E6 semilla 42 superior a 5 %',validez='Exploratoria. Ajustado con las 48 páginas. Sin validación externa.',
             criterio='Mínimo Brier de exclusión de grupo, 25 grupos',frecuencias=folds.elegida.value_counts().to_dict(),
             versiones=[np.__version__,pd.__version__,sklearn.__version__],
             huellas={f.name:sha(f) for f in [data/'ajuste_48.csv',data/'visuales_48.csv',data/'base_48.csv',HERE/'plan.json']})
    savej(prm,out/'modelo_48.json')
    savecsv(folds,out/'rondas.csv')
    preds={'Anidada anterior':prev.anidada.to_numpy(),'Anidada nueva':sel,**fixed,
           'Inestabilidad directa':d.inestabilidad.to_numpy()}
    sub=d[['grupo','archivo','distancia_celdas','celdas_referencia','CER_celdas']].copy()
    sub['evento']=y
    for name,p in preds.items():sub[name]=p
    savecsv(sub,out/'predicciones.csv')
    # Remuestreo por grupos de las predicciones emparejadas, sin reentrenar.
    gr,ind=np.unique(groups,return_inverse=True)
    rng=np.random.default_rng(42)
    weights=rng.multinomial(len(gr),[1/len(gr)]*len(gr),size=10000)[:,ind].astype(float)
    wp,wn=weights[:,y==1],weights[:,y==0]
    den=wp.sum(1)*wn.sum(1)
    valid=den>0
    print('Remuestreos válidos:',int(valid.sum()))
    def replicates(p):
        diff=p[y==1,None]-p[None,y==0]
        scores=(diff>0)+.5*(diff==0)
        return (((wp@scores)*wn).sum(1)[valid])/den[valid]
    def ci(v):return np.percentile(v,[2.5,97.5])
    rows=[];stats=[];sensitivity=[]
    for name,p in preds.items():
        roc=roc_auc_score(y,p)
        z=replicates(p)
        b=None if name=='Inestabilidad directa' else ((y-p)**2)
        if name=='Anidada anterior':
            basez=z.copy();baser=roc;baseb=b
        lo,hi=ci(z);ld,hd=ci(z-basez)
        row=dict(metodo=name,AUROC=roc,inf=lo,sup=hi,dif_AUROC=roc-baser,dif_inf=ld,dif_sup=hd,
                 Brier=None if b is None else float(b.mean()),AURC=aurc(cer,p))
        if b is not None:
            l,h=ci((weights@(b-baseb))/weights.sum(1))
            row.update(dif_Brier=float((b-baseb).mean()),dif_Brier_inf=l,dif_Brier_sup=h)
        rows.append(row)
        for label in [1,2]:
            mask=(d.orden_grupo!=label).to_numpy()
            assert mask.sum()==36
            sensitivity.append(dict(metodo=name,grupo_omitido=label,restantes=mask.sum(),eventos=y[mask].sum(),AUROC=roc_auc_score(y[mask],p[mask])))
        for k in [12,24,36]:
            ix=np.argsort(p,kind='stable')[:k]
            stats.append(dict(metodo=name,aceptadas=k,superan_5=int(y[ix].sum()),CER_macro_pct=100*cer[ix].mean(),
                              empates_en_limite=int(np.sum(p==p[ix[-1]]))))
    savecsv(rows,out/'resumen.csv')
    savecsv(sensitivity,out/'sensibilidad.csv')
    savecsv(stats,out/'cobertura.csv')
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    print('Candidato para una prueba futura',win,prm['frecuencias'])
    print(pd.DataFrame(sensitivity).pivot(index='metodo',columns='grupo_omitido',values='AUROC').round(4))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Ejecutar sin -O')
    a=argparse.ArgumentParser()
    a.add_argument('datos',type=Path)
    a.add_argument('salida',type=Path)
    args=a.parse_args()
    with threadpool_limits(limits=1):evaluate(args.datos,args.salida)
