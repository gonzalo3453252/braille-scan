"""Repetir la selección de radio y umbral de la variante óptica sobre el desarrollo."""
from pathlib import Path
from itertools import product
from rapidfuzz.distance import Levenshtein
from autonomo import grade,read
import json
import numpy as np
dev=[q for q in json.loads(Path('refs.json').read_text('utf8')) if q['dataset_id']=='dsbi' and q['grupo']=='desarrollo']
assert len(dev)==35
rows=[]
for i,q in enumerate(dev):
    with np.load('dev%d.npz'%i) as a:rows.append((q['ref'],grade(a['p'],a['f'])))
res=[]
for par in product([5.,6.,7.,8.7],[.3,.4,.5,.6,.7,.8]):
    dist=[Levenshtein.distance(r,read(m,*par)) for r,m in rows]
    res.append((sum(dist),par))
print('Desarrollo con OpenCV. Mejor distancia y parámetros',min(res))
