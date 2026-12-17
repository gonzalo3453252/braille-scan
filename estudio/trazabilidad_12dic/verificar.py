"""Recalcula las 16 regresiones con las funciones del cuaderno 10 de la versión v1.9.1-repro.1.
Ejecutar con Python 3.12, NumPy, pandas, SciPy y scikit-learn 1.6.1.
"""
from pathlib import Path
base=Path(__file__).resolve().parent
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
SEMILLA=42
C_LOGISTICA=1.
N_BINS=5
CONFIANZA = ["conf_media", "conf_p10", "fraccion_patron_vacio"]
GEOMETRIA = ["log_cajas", "log_renglones", "dispersion_altura", "dispersion_paso"]
CALIDAD = ["log_nitidez", "contraste", "fraccion_extremos"]
MODELOS_RIESGO = {
    "Confianza": CONFIANZA,
    "Geometría": GEOMETRIA,
    "Calidad": CALIDAD,
    "Combinada": CONFIANZA + GEOMETRIA + CALIDAD,
}
def indicador_error(tabla, porcentaje):
    # Comparamos enteros para clasificar correctamente los casos justo en el umbral.
    return (100 * tabla["distancia_celdas"] > porcentaje * tabla["celdas_referencia"]).astype(int)


def nueva_regresion():
    return make_pipeline(
        StandardScaler(),
        # lbfgs usa regularización L2 de forma predeterminada.
        LogisticRegression(C=C_LOGISTICA, solver="lbfgs", max_iter=2000),
    )


def pliegues_por_grupo(tabla):
    y = tabla["evento"].to_numpy()
    grupos_val = tabla["grupo"].to_numpy()
    min_grupos = min(tabla.loc[tabla["evento"].eq(c), "grupo"].nunique() for c in (0, 1))
    for k in range(min(5, min_grupos), 1, -1):
        for semilla in range(SEMILLA, SEMILLA + 10):
            divisor = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=semilla)
            lotes = list(divisor.split(np.zeros(len(tabla)), y, grupos_val))
            if all(len(ajuste) and len(cal) and np.unique(y[ajuste]).size == 2 for ajuste, cal in lotes):
                return lotes
    return []


def curva_riesgo(cer, pred):
    orden = np.argsort(pred, kind="stable")
    p, err = pred[orden], cer[orden]
    inicios = np.r_[0, np.flatnonzero(np.diff(p)) + 1]
    tamanos = np.diff(np.r_[inicios, len(p)])
    medios = np.add.reduceat(err, inicios) / tamanos
    return np.cumsum(np.repeat(medios, tamanos)) / np.arange(1, len(p) + 1)


def metricas(cer, y, pred):
    return {
        "AUROC": float(roc_auc_score(y, pred)) if y.min() != y.max() else np.nan,
        "Brier": float(np.mean((pred - y) ** 2)),
        "AURC": float(curva_riesgo(cer, pred).mean()),
    }


def tabla_calibracion(y, pred):
    indices = np.minimum((pred * N_BINS).astype(int), N_BINS - 1)
    filas = []
    for i in range(N_BINS):
        mascara = indices == i
        n = int(mascara.sum())
        filas.append({
            "bin": i + 1, "limite_inferior": i / N_BINS, "limite_superior": (i + 1) / N_BINS,
            "n": n, "prob_media": pred[mascara].mean() if n else np.nan,
            "fraccion_observada": y[mascara].mean() if n else np.nan,
        })
    tabla = pd.DataFrame(filas)
    diferencia = (tabla["prob_media"] - tabla["fraccion_observada"]).abs()
    return tabla, float((diferencia * tabla["n"]).sum() / len(y))
datos=pd.read_csv(base/'senales_98.csv')
ref=pd.read_csv(base/'riesgo_16.csv').rename(columns={'umbral':'umbral_CER_pct','modelo':'regresion'})
assert datos.groupby('grupo').orden_grupo.nunique().max()==1
assert datos.groupby('orden_grupo').grupo.nunique().max()==1
datos['grupo']=datos.orden_grupo
print(datos.groupby('particion').nunique().iloc[:,:2])
v,t=[datos[datos.particion==x] for x in ['val','test']]
for c in ('archivo','grupo'): assert not set(v[c]) & set(t[c])
out=[]
for umbral in (3,5,10,15):
 val,test=[x.assign(evento=indicador_error(x,umbral)).reset_index(drop=True) for x in (v,t)]
 pliegues=pliegues_por_grupo(val)
 for tipo,cols in MODELOS_RIESGO.items():
  modelo=nueva_regresion().fit(val[cols],val.evento)
  p=modelo.predict_proba(test[cols])[:,1]
  m=metricas(test.CER_celdas.to_numpy(),test.evento.to_numpy(),p)
  ece=np.nan
  if pliegues:
   pred=np.empty(len(val))
   for ajuste,cal in pliegues:
    assert not set(val.loc[ajuste,'grupo']) & set(val.loc[cal,'grupo'])
    pred[cal]=nueva_regresion().fit(val.loc[ajuste,cols],val.loc[ajuste,'evento']).predict_proba(val.loc[cal,cols])[:,1]
   _,ece=tabla_calibracion(val.evento.to_numpy(),pred)
  m['ECE_validacion']=ece
  orig=ref[(ref.umbral_CER_pct==umbral)&(ref.regresion==tipo)].iloc[0]

  for k,valor in m.items():
   assert np.isclose(orig[k],valor,atol=1e-9,rtol=0,equal_nan=True), (umbral,tipo,k,valor,orig[k])
  out.append(dict(umbral=umbral,modelo=tipo,**m))
print(pd.DataFrame(out).to_string(index=False))
t=pd.read_csv(base/'semillas_50.csv')
assert t.sha256_foto.nunique()==len(t)==50 and t.referencia.sum()==13013
for k in t.columns:
 if k.endswith('_ediciones'):
  print(k,int(t[k].sum()),round(100*t[k].sum()/t.referencia.sum(),4))
p=pd.read_csv(base/'particiones.csv')
assert p.groupby(['corpus','documento']).particion.nunique().max()==1
a=pd.read_csv(base/'auditoria_116.csv')
assert a.id.nunique()==len(a)==116
for split in ['train','test']:
 for var in ['archivo','documento']:
  assert set(a[var+'_'+split])<=set(p[p.particion==split][var])
h=pd.read_csv(base/'cruce_15.csv')
assert len(h)==15 and set(h.id_auditoria_116.dropna())=={'P004','P009','P010'}
print('Verificación terminada.')
