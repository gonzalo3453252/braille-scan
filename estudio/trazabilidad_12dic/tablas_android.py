"""Recalcula las Tablas 10 y 11 con los conteos de Android y el índice de Zenodo."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ORDEN = {
    'difusa': 'Luz difusa', 'luz_debil': 'Luz débil',
    'oblicua': 'Perspectiva oblicua', 'curvada': 'Curvatura',
    'desenfoque': 'Desenfoque', 'pantalla': 'Pantalla',
    'fragmento': 'Fragmento', 'doble_cara': 'Doble cara simulada',
    'sin_braille': 'Controles sin braille',
}


def pct(valor):
    return f'{100 * valor:.2f}'.replace('.', ',')


def calcular(resultados, indice):
    with resultados.open(encoding='utf-8-sig', newline='') as fh:
        casos = list(csv.DictReader(fh))
    refs = [json.loads(s) for s in indice.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    mapa = {r['sha256']: r for r in refs}
    if len(mapa) != 60 or len(refs) != 60 or any(r['particion'] != 'prueba' for r in refs):
        raise ValueError('Se necesitan las 60 referencias únicas de prueba.')
    if Counter(r['condicion'] for r in refs) != {k: 12 if k == 'sin_braille' else 6 for k in ORDEN}:
        raise ValueError('Revisar la distribución de condiciones.')
    grupos = {('real','general'): 'Angelina / General', ('real','doble-cara'): 'Angelina / Doble cara',
              ('sintetica','general'): 'Sintéticas en español / General'}
    lotes = {k: {} for k in grupos}
    for r in casos:
        lote = lotes[r['grupo'],r['perfil']]
        h = r['sha256_foto']
        if h in lote:
            raise ValueError('Imagen repetida en un modo de lectura.')
        n,e,l = (int(r[c]) for c in ('referencia','ediciones','celdas_leidas'))
        if min(n,e,l) < 0 or sum(int(r[c]) for c in ('omisiones','sustituciones','inserciones')) != e:
            raise ValueError('Conteos incompatibles.')
        if r['grupo'] == 'sintetica':
            if n != mapa[h]['celdas'] or (n == 0) != (mapa[h]['condicion'] == 'sin_braille'):
                raise ValueError('Discrepancia de referencia entre Android y Zenodo.')
        lote[h] = (n,e,l)
    g,d,s = lotes.values()
    if len(g) != 50 or g.keys() != d.keys() or any(g[h][0] != d[h][0] for h in g):
        raise ValueError('Los dos modos requieren las mismas 50 referencias reales.')
    if s.keys() != mapa.keys():
        raise ValueError('Los registros sintéticos y las referencias deben coincidir por SHA-256.')

    def resumir(filas):
        positivos = [n for n,_,_ in filas if n]
        ediciones = sum(e for _,e,_ in filas)
        micro = pct(ediciones/sum(positivos)) if positivos else '—'
        macro = pct(mean(e/n for n,e,_ in filas if n)) if positivos else '—'
        rango = f'{min(positivos)}–{max(positivos)}' if positivos else '—'
        excesos = sum(e>n for n,e,_ in filas if n)
        return str(len(filas)), f'{sum(positivos):,}'.replace(',', ' '), str(ediciones), micro, macro, rango, str(excesos)

    t10,t11 = [],[]
    for clave, nombre in grupos.items():
        t10.append([nombre, *resumir(list(lotes[clave].values()))[:5]])
    for condicion, nombre in [*ORDEN.items(), (None,'Total')]:
        filas = [v for h,v in s.items() if condicion is None or mapa[h]['condicion']==condicion]
        cantidad,_,_,micro,macro,rango,excesos = resumir(filas)
        t11.append([nombre,cantidad,rango,macro,micro,excesos])
    return t10,t11,sum(l>0 for n,_,l in s.values() if not n)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('referencias',type=Path,help='datos/prueba/referencias.jsonl del depósito de datos')
    parser.add_argument('--resultados',type=Path,default=Path(__file__).resolve().parents[1]/'resultados/cer_android_1.9_por_imagen.csv')
    args=parser.parse_args()
    t10,t11,falsos=calcular(args.resultados,args.referencias)
    for titulo,tabla in [('Tabla 10',t10),('Tabla 11',t11)]:
        print(titulo)
        for fila in tabla:
            print(' | '.join(fila))
    print('Controles con lectura:', falsos, 'de 12')
