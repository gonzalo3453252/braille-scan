from pathlib import Path
import csv
import json
import numpy as np
import os
from collections import defaultdict

base = Path(__file__).resolve().parent
root = base / 'datos'
salida = Path(os.environ.get('BRAILLESCAN_SALIDA', base / 'salida'))
salida.mkdir(parents=True, exist_ok=True)
src = root / 'V8_por_pagina.csv'
v9 = root / 'V9_por_pagina.csv'
models = {'V1': 'V1_Angelina_seed42', 'E5': 'V3_E5_Visual_Compatible_seed42', 'E6': 'V3_E6_Aumentos_Controlados_seed42'}
sources = ['angelina', 'dsbi', 'ibero']

def table(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def metric(vals):
    vals = np.array(vals, dtype=float)
    numerator, denominator = vals.sum(axis=0)
    return float(numerator / denominator)

def values(row):
    return (float(row['dist_celda']), float(row['n_celda']))

def bootstrap(keys, left, right):
    per_group = defaultdict(lambda: np.zeros(4))
    for key in keys:
        per_group[key[0]] += (*left[key], *right[key])
    observed = np.array(list(per_group.values()))
    rng = np.random.default_rng(42)
    together = observed[rng.integers(len(observed), size=(10000, len(observed)))].sum(axis=1)
    boot = together[:, 2] / together[:, 3] - together[:, 0] / together[:, 1]
    return [float(x) for x in np.quantile(boot, [0.025, 0.975])]

raw = table(src)
result = {}
for source in sources:
    selected = {}
    for name, model in models.items():
        picked = [r for r in raw if r['modelo'] == model and r['fuente'] == source and float(r['n_celda'] or 0) > 0]
        selected[name] = {(r['grupo'], r['archivo']): values(r) for r in picked}
        assert len(selected[name]) == len(picked)
    keys = sorted(set.intersection(*(set(lookup) for lookup in selected.values())))
    assert all(len(keys) == len(lookup) for lookup in selected.values())
    assert all(len({selected[m][key][1] for m in models}) == 1 for key in keys)
    point = {name: metric([lookup[key] for key in keys]) for name,lookup in selected.items()}
    result[source] = {
        'casos': len(keys),
        'grupos': len({k[0] for k in keys}),
        'cer': point,
        'cambios': {
            f'{right}-{left}': {
                'estimacion': point[right] - point[left],
                'ic95': bootstrap(keys, selected[left], selected[right]),
            }
            for left,right in [('V1','E5'),('E5','E6'),('V1','E6')]
        },
    }
e6 = {source: {} for source in sources}
for r in raw:
    if r['modelo'].startswith('V3_E6_Aumentos_Controlados_seed') and r['fuente'] in sources and float(r['n_celda'] or 0)>0:
        seed = r['modelo'].rsplit('seed', 1)[1]
        e6[r['fuente']].setdefault(seed, []).append(values(r))
e6 = {s: {seed: metric(v) for seed,v in by_seed.items()} for s,by_seed in e6.items()}
v9_result = {}
for profile in ('original','recalibrado','cajas_anotadas'):
    rows=[r for r in table(v9) if r['perfil']==profile]
    v9_result[profile] = {
        'cases':len(rows),
        'cer': metric([(float(r['distancia_celdas']),float(r['longitud_referencia'])) for r in rows]),
        **{key:sum(int(r[key]) for r in rows) for key in ('inserciones','omisiones','sustituciones')},
    }
expected = [r for r in table(root/'V8_metricas_visuales.csv') if r['modelo'] in models.values() and r['fuente'] in sources and r['metrica']=='CER_celdas_ordenadas']
reverse = {model:name for name,model in models.items()}
assert len(expected) == 9
for r in expected:
    assert np.isclose(float(r['valor']),result[r['fuente']]['cer'][reverse[r['modelo']]])
out={'paired':result, 'seeds':e6, 'v9':v9_result}

(salida/'contrastes.json').write_text(json.dumps(out,indent=2)+'\n', encoding='utf-8')
filas_semillas = []
for fuente, nombre in (('angelina','Angelina'),('dsbi','DSBI')):
    items = table(root/f'V1_{nombre}_por_pagina_CPU.csv')
    for seed in ('42','123','2026'):
        filas = [r for r in items if r['modelo']==f'V1_Angelina_seed{seed}']
        assert len(filas)==(50 if fuente=='angelina' else 133)
        estimacion = metric([values(row) for row in filas])
        for modelo, cer, procedencia in (('V1',estimacion,'CPU'),('E6',e6[fuente][seed],'V8')):
            filas_semillas.append(dict(fuente=fuente,casos=len(filas),modelo=modelo,semilla=seed,cer_celdas=cer,procedencia=procedencia))
with (salida/'semillas.csv').open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(filas_semillas[0]))
    writer.writeheader()
    writer.writerows(filas_semillas)
print(salida)
