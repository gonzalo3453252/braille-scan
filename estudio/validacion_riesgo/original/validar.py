"""Validación local de Braille Scan. Python 3.12, véase LEEME.md."""
from pathlib import Path
import argparse, ast, csv, hashlib, json, warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.optimize import OptimizeWarning
from threadpoolctl import threadpool_limits
# SciPy reciente omite el parámetro de impresión que aún envía sklearn 1.6.1.
warnings.filterwarnings('ignore', message='Unknown solver options: iprint',category=OptimizeWarning)
HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'protocolo.json').read_text('utf-8'))
def sha(f):
    return hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def save(f,obj):
    f.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
def tab(f,rows):
    pd.DataFrame(rows).to_csv(f,index=False,encoding='utf-8-sig',float_format='%.15g',lineterminator='\n')
def funcs(repo):
    # Importar exclusivamente funciones y constantes del cuaderno verificado.
    nb=next((repo/'estudio/cuadernos').glob('10_*.ipynb'))
    assert sha(nb)==P['cuaderno_sha256_lf']
    wanted={'nueva_regresion','pliegues_por_grupo','indicador_error','tabla_calibracion',
            'curva_riesgo','metricas','bootstrap_grupos'}
    constants={'SEMILLA','C_LOGISTICA','N_BINS','REPETICIONES_IC','CONFIANZA','GEOMETRIA','CALIDAD','MODELOS_RIESGO','UMBRALES_CER'}
    exported=[]
    for i,cell in enumerate(json.loads(nb.read_text('utf-8'))['cells']):
        if i not in [4,10,12,14]:continue
        for node in ast.parse(''.join(cell['source'])).body:
            if isinstance(node,ast.FunctionDef) and node.name in wanted:exported.append(node)
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in constants:exported.append(node)
    exec(compile(ast.Module(body=exported,type_ignores=[]),str(nb),'exec'),globals())
    assert globals().keys() >= (wanted|constants)
    assert list(MODELOS_RIESGO)==P['orden'] and SEMILLA==42 and C_LOGISTICA==1 and N_BINS==5
    assert tuple(UMBRALES_CER)==(3,5,10,15) and REPETICIONES_IC==1200
def split(repo,out):
    src=repo/'estudio/trazabilidad_12dic'
    df=pd.read_csv(src/'senales_98.csv')
    assert len(df)==98 and df.archivo.nunique()==98
    parts=pd.read_csv(src/'particiones.csv')
    ids=set(parts[parts.corpus=='angelina'][['particion','documento','archivo']].itertuples(index=False,name=None))
    assert set(df[['particion','grupo','archivo']].itertuples(index=False,name=None))<=ids
    v,t=[df[df.particion==p] for p in ['val','test']]
    assert (len(v),v.grupo.nunique(),len(t),t.grupo.nunique())==(48,25,50,50)
    for col in ('grupo','archivo','orden_grupo'):
        assert set(v[col]).isdisjoint(t[col])
    assert np.allclose(df.distancia_celdas/df.celdas_referencia,df.CER_celdas,rtol=0,atol=1e-12)
    # Conservar la precisión numérica y el orden original sin reserializar los valores.
    with (src/'senales_98.csv').open(encoding='utf-8-sig') as h:rows=list(csv.DictReader(h))
    for part,name in [('val','ajuste_48.csv'),('test','prueba_50.csv')]:
        with (out/name).open('w',encoding='utf8',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            wr.writeheader()
            wr.writerows([r for r in rows if r['particion']==part])
    print('Sin coincidencias de grupo o archivo. Particiones cotejadas con el inventario.')
def fit_one(x,y,cols,train,ix):
    assert len(np.unique(y[train]))==2 and not np.any(train & ix)
    model=nueva_regresion().fit(x[train][:,cols],y[train])
    return model.predict_proba(x[ix][:,cols])[:,1]
def choose(out):
    # El proceso de selección lee solo las 48 filas de ajuste.
    v=pd.read_csv(out/'ajuste_48.csv')
    assert len(v)==48 and set(v.particion)=={'val'} and v.grupo.nunique()==25
    g=v.grupo.to_numpy()
    groups=np.unique(g)
    cols=MODELOS_RIESGO['Combinada']
    x=v[cols].to_numpy()
    y=indicador_error(v,P['umbral_CER']).to_numpy()
    assert y.sum()==12
    models=list(MODELOS_RIESGO)
    n=len(models)
    all_p=np.zeros((len(v),n))
    nested=np.zeros(len(v))
    flat=np.zeros(len(v))
    selected=np.full(len(v),'',dtype=object)
    decisions=[]
    # Un ajuste que excluye dos grupos sirve para ambas orientaciones de ese par.
    for k,name in enumerate(models):
        indices=[cols.index(c) for c in MODELOS_RIESGO[name]]
        loss=np.zeros(len(groups))
        for i,gi in enumerate(groups):
            a=g==gi
            all_p[a,k]=fit_one(x,y,indices,~a,a)
            flat[a]=y[~a].mean()
            for j in range(i+1,len(groups)):
                b=g==groups[j]
                withheld=a|b
                z=fit_one(x,y,indices,~withheld,withheld)
                err=(z-y[withheld])**2
                loss[i]+=err[b[withheld]].sum()
                loss[j]+=err[a[withheld]].sum()
        if k==0:inside=np.zeros((len(groups),n))
        inside[:,k]=loss/np.array([(g!=gi).sum() for gi in groups])
    for i,gi in enumerate(groups):
        mask=g==gi
        j=int(inside[i].argmin())
        nested[mask]=all_p[mask,j]
        selected[mask]=models[j]
        decisions.append({'grupo_excluido':gi,'n_excluidas':int(mask.sum()),'elegida':models[j],
                         **{name:inside[i,k] for k,name in enumerate(models)}})
    brier=np.mean((all_p-y[:,None])**2,axis=0)
    winner=models[int(brier.argmin())]
    rows=[]
    for label,pr in list(zip(models,all_p.T))+[('Selección anidada',nested),('Prevalencia de ajuste',flat)]:
        row=metricas(v.CER_celdas.to_numpy(),y,pr)
        rows.append(dict(modelo=label,**row))
    tab(out/'interno.csv',rows)
    tab(out/'seleccion_por_grupo.csv',decisions)
    tab(out/'predicciones_internas.csv',v[['grupo','archivo']].assign(evento=y,**dict(zip(models,all_p.T)),
                                                         eleccion=selected,anidada=nested,prevalencia=flat))
    lock={'protocolo_sha256':sha(HERE/'protocolo.json'),'ajuste_sha256':sha(out/'ajuste_48.csv'),
        'seleccion':winner,'variables':MODELOS_RIESGO[winner],'C':C_LOGISTICA,'evento_CER_mayor_que':5,
        'grupos_externos':len(decisions),'grupos_internos':len(decisions)-1,
        'frecuencias':{name:int(sum(d['elegida']==name for d in decisions)) for name in models},
        'scikit_learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__}
    save(out/'seleccion.json',lock)
    print(pd.DataFrame(rows).round(6).to_string(index=False))
    print('Selección',winner,lock['frecuencias'],sha(out/'seleccion.json'))
def score(repo,out,raw):
    lock=json.loads((out/'seleccion.json').read_text(encoding='utf8'))
    assert lock['protocolo_sha256']==sha(HERE/'protocolo.json') and lock['ajuste_sha256']==sha(out/'ajuste_48.csv')
    assert lock['variables']==MODELOS_RIESGO[lock['seleccion']] and lock['evento_CER_mayor_que']==5
    v,t=[pd.read_csv(out/q) for q in ['ajuste_48.csv','prueba_50.csv']]
    assert set(t.particion)=={'test'} and len(t)==t.grupo.nunique()==50
    for c in ['archivo','grupo','orden_grupo']:assert not set(t[c])&set(v[c])
    for q in (v,t):q['grupo']=q.orden_grupo
    ref=pd.read_csv(repo/'estudio/reproduccion/datos/metricas_por_umbral.csv')
    if raw:
        regs=json.loads((raw/'regresiones.json').read_text(encoding='utf-8-sig'))
        scores=pd.read_csv(raw/'riesgo_por_pagina.csv')
        original=pd.read_csv(raw/'senales_por_pagina.csv')
        protocol=json.loads((raw/'protocolo_alerta.json').read_text(encoding='utf-8-sig'))
        assert protocol['umbrales_CER_pct']==list(UMBRALES_CER) and protocol['C']==1 and protocol['semilla']==42
        assert protocol['checkpoint']=='V3_E6_Aumentos_Controlados_seed42'
        for df,pt in [(v,'val'),(t,'test')]:
            f=original[original.particion==pt].reset_index(drop=True)
            fields=['distancia_celdas','celdas_referencia']+MODELOS_RIESGO['Combinada']
            assert np.allclose(f[fields],df[fields],rtol=0,atol=1e-12)
            assert f.grupo.nunique()==df.grupo.nunique()
            assert np.array_equal(f.grupo.to_numpy()[:,None]==f.grupo.to_numpy(),df.grupo.to_numpy()[:,None]==df.grupo.to_numpy())
        for c in ['grupo','archivo']:assert not set(original[original.particion=='val'][c])&set(original[original.particion=='test'][c])
    rows=[];pred5={};rawaudit=[]
    for cut in UMBRALES_CER:
        a=v.assign(evento=indicador_error(v,cut))
        e=t.assign(evento=indicador_error(t,cut))
        splits=pliegues_por_grupo(a)
        y=e.evento.to_numpy()
        cer=e.CER_celdas.to_numpy()
        for name,cols in MODELOS_RIESGO.items():
            model=nueva_regresion().fit(a[cols],a.evento)
            p=model.predict_proba(e[cols])[:,1]
            if cut==5:pred5[name]=p
            m=metricas(cer,y,p)
            m.update(bootstrap_grupos(e,cer,y,p))
            oof=np.full(len(a),np.nan);ids=np.zeros(len(a),int)
            for j,(train,val) in enumerate(splits,1):
                assert not set(a.loc[train,'grupo'])&set(a.loc[val,'grupo'])
                assert not ids[val].any()
                ids[val]=j
                oof[val]=nueva_regresion().fit(a.loc[train,cols],a.loc[train,'evento']).predict_proba(a.loc[val,cols])[:,1]
            if splits:assert ids.min()>0 and np.isfinite(oof).all()
            m['ECE_validacion']=tabla_calibracion(a.evento.to_numpy(),oof)[1] if splits else np.nan
            exp=ref[(ref.umbral_CER_pct==cut)&(ref.regresion==name)].iloc[0]
            for k,value in m.items():
                assert np.isclose(exp[k],value,rtol=0,atol=1e-9,equal_nan=True),(name,cut,k,exp[k],value)
            rows.append(dict(umbral=cut,modelo=name,elegida=(cut==5 and name==lock['seleccion']),**m))
            if raw:
                reg=next(r for r in regs if r['umbral_CER_pct']==cut and r['regresion']==name)
                assert cols==reg['variables'] and reg['C']==1 and reg['pliegues_calibracion']==len(splits)
                scaler,lr=model.steps[0][1],model.steps[1][1]
                vals=[('media_variables',scaler.mean_),('escala_variables',scaler.scale_),('coeficientes',lr.coef_[0]),('intercepto',lr.intercept_)]
                dif={k:float(np.max(np.abs(np.array(reg[k])-np.asarray(z)))) for k,z in vals}
                for phase,part,pr in [('validacion_fuera_de_pliegue','val',oof),('prueba_archivada','test',p)]:
                    r=scores[(scores.umbral_CER_pct==cut)&(scores.regresion==name)&(scores.fase_probabilidad==phase)]
                    if phase.startswith('val') and not splits:
                        assert len(r)==0
                        continue
                    ix=original[original.particion==part].set_index(['grupo','archivo']).index
                    rr=r.set_index(['grupo','archivo']).loc[ix]
                    if part=='val':assert np.array_equal(rr.pliegue.to_numpy(),ids)
                    dif[part]=float(np.max(np.abs(rr.riesgo.to_numpy()-pr)))
                assert max(dif.values())<1e-9,dif
                rawaudit.append(dict(umbral=cut,modelo=name,**dif))
    tab(out/'replica_16.csv',rows)
    if raw:tab(out/'cotejo_local.csv',rawaudit)
    y=indicador_error(t,5).to_numpy();cer=t.CER_celdas.to_numpy()
    tab(out/'prueba_predicha.csv',t[['archivo']].assign(CER=cer,evento=y,**pred5))
    # Diferencia en las mismas páginas con los dos modelos ya ajustados.
    rng=np.random.default_rng(SEMILLA)
    order=np.argsort(t.orden_grupo.to_numpy())
    def contrast(ix):
        d1,d0=[metricas(cer[ix],y[ix],pred5[name][ix]) for name in ('Combinada','Confianza')]
        return {k:d1[k]-d0[k] for k in d1}
    point=contrast(order)
    pairs=pd.DataFrame([contrast(order[rng.integers(0,len(t),size=len(t))]) for _ in range(REPETICIONES_IC)])
    diffs=[]
    for k in point:
        lo,hi=np.percentile(pairs[k].dropna(),[2.5,97.5])
        diffs.append(dict(metrica=k,diferencia=point[k],inferior=lo,superior=hi,n=int(pairs[k].count())))
    tab(out/'contraste_pareado.csv',diffs)
    print('Coinciden las 16 regresiones, 12 ECE estimables y los intervalos del cuaderno 10.')
    print('Elección por Brier de ajuste:',lock['seleccion'])
    print(pd.DataFrame(diffs).round(6).to_string(index=False))
    if raw:print('Máxima diferencia local:',pd.DataFrame(rawaudit).iloc[:,2:].max().max())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('fase',choices=['separar','seleccionar','evaluar'])
    parser.add_argument('repo',type=Path)
    parser.add_argument('salida',type=Path)
    parser.add_argument('--originales',type=Path)
    args=parser.parse_args()
    if not __debug__: raise RuntimeError('Ejecutar sin -O para conservar las verificaciones.')
    args.salida.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        if args.fase=='separar':split(args.repo,args.salida)
        else:
            funcs(args.repo)
            if args.fase=='seleccionar':choose(args.salida)
            if args.fase=='evaluar':score(args.repo,args.salida,args.originales)
