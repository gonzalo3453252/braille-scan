"""Genera el inventario a partir del ZIP del DOI 10.5281/zenodo.25068120.
Python 3.10+. Solo biblioteca estándar. No extrae ni ejecuta los pesos.
Uso: python verificar_pesos.py Braille_Scan_Software_1.9.1-repro.1.zip
Redirigir la salida a un CSV si se desea conservar la tabla.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import pickletools
import sys
from zipfile import ZipFile

PREFIJO = 'braille-scan-1.9.1-repro.1/estudio/modelos/'
MD5 = 'e655075803cefc66d5bd8f260d2bb6f3'
GIT = '3c904392848cfb3871921d62f7ca256388628eb5'

def exigir(v, mensaje):
    if not v:
        raise ValueError(mensaje)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def metadatos(b):
    # Lectura estatica de constantes, sin deserializar el checkpoint.
    with ZipFile(io.BytesIO(b)) as z:
        ops = list(pickletools.genops(z.read('best/data.pkl')))
    r = {}
    for i, (op, key, _) in enumerate(ops):
        if op.name != 'BINUNICODE' or key not in ('model','seed','pretrained','license','version'):
            continue
        tip, valor, _ = next(x for x in ops[i+1:] if 'PUT' not in x[0].name)
        if tip.name.startswith(('BININT','BINUNICODE')):
            r[key] = str(valor)
        elif tip.name in ('NEWTRUE','NEWFALSE'):
            r[key] = str(tip.name=='NEWTRUE').lower()
    exigir('AGPL-3.0' in r['license'], 'Falta el aviso del detector')
    return r

def inspeccion(archivo):
    b = Path(archivo).read_bytes()
    exigir(hashlib.md5(b).hexdigest()==MD5, 'ZIP distinto del registro de Zenodo del 12/12/2026')
    filas = []
    def anotar(nombre, datos):
        partes = nombre.split('/')
        fam = 'Android' if nombre.startswith('android/') else ('V5' if partes[0]=='v5' else partes[1])
        linea = dict(archivo=nombre,grupo=fam,bytes=len(datos),sha256=sha(datos),
                     licencia_declarada='AGPL-3.0-only',aviso_interno_AGPL='',
                     ultralytics='',inicio_best_pt='',pretrained='',semilla_detector='',coincide_con='')
        if nombre.endswith('best.pt'):
            campos = metadatos(datos)
            linea.update(aviso_interno_AGPL='sí',ultralytics=campos['version'],
                         inicio_best_pt=campos['model'],pretrained=campos['pretrained'],
                         semilla_detector=campos['seed'])
        elif nombre.endswith('.onnx') and b'AGPL-3.0 License' in datos:
            linea['aviso_interno_AGPL']='sí'
        for otra in filas:
            if otra['sha256']==linea['sha256']:
                linea['coincide_con']=otra['archivo']
                break
        filas.append(linea)
    with ZipFile(io.BytesIO(b)) as z:
        raw=z.read(PREFIJO+'manifiesto.json')
        blob=b'blob '+str(len(raw)).encode()+bytes([0])+raw
        exigir(hashlib.sha1(blob).hexdigest()==GIT, 'Manifiesto distinto del blob publicado en GitHub')
        manifiesto=json.loads(raw)
        exigir(len(manifiesto)==18,'Longitud del manifiesto')
        for f in manifiesto:
            k=f['archivo']
            datos=z.read(PREFIJO+k)
            exigir(sha(datos)==f['sha256'] and len(datos)==f['bytes'], k)
            exigir(f['licencia']=='AGPL-3.0-only', k)
            if k.endswith('.zip'):
                with ZipFile(io.BytesIO(datos)) as embebido:
                    for elemento in sorted(embebido.namelist()):
                        if elemento.endswith('.onnx'):
                            anotar(k+'!/'+elemento, embebido.read(elemento))
            else:
                anotar(k,datos)
    exigir(len(filas)==45 and len({r['sha256'] for r in filas})==44,'Inventario no esperado')
    exigir(sum(r['pretrained']=='false' for r in filas)==7,'Detectores del estudio')
    exigir(sum(r['pretrained']=='true' for r in filas)==1,'Detector anterior')
    return filas

if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit(__doc__)
    sys.stdout.reconfigure(encoding='utf-8',newline='')
    resultado=inspeccion(sys.argv[1])
    w=csv.DictWriter(sys.stdout,fieldnames=list(resultado[0]))
    w.writeheader()
    w.writerows(resultado)
