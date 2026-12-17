"""Comprueba localmente las dos entregas de Zenodo sin transmitir datos.
Uso: python cotejar_depositos.py DIRECTORIO_ANGELINA DIRECTORIO_DSBI CARPETA_ZIP
Entradas: las raíces de las distribuciones originales y la carpeta de ambos
ZIP publicados. No hay que ejecutar, extraer ni deserializar los modelos.
"""
from collections import Counter
from hashlib import md5, sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from io import BytesIO
import argparse
import json

# Huellas publicadas en https://zenodo.org/api/records/<identificador>.
depositos = [
    ('25067034','Braille_Scan_Dataset_Sintetico_v1.0.zip','c873822f4f196e2d1ec415f7dbaba189'),
    ('25068120','Braille_Scan_Software_1.9.1-repro.1.zip','e655075803cefc66d5bd8f260d2bb6f3'),
]

def exigir(condicion, texto):
    if not condicion:
        raise ValueError(texto)

def fuentes(angelina, dsbi):
    hashes=set()
    # La colección DSBI contiene 343 JPEG, con 253 contenidos distintos.
    for nombre, folder, cantidad in [('Angelina',angelina,337),('DSBI',dsbi,253)]:
        fotos=set()
        archivos=set()
        for f in folder.rglob('*'):
            if not f.is_file() or '.git' in f.parts:
                continue
            ext=f.suffix.lower()
            if ext not in ('.jpg','.jpeg','.json','.csv','.txt') or f.name in ('train.txt','val.txt','test.txt'):
                continue
            huella=sha256(f.read_bytes()).digest()
            if ext in ('.jpg','.jpeg'):
                fotos.add(huella)
            archivos.add(huella)
        exigir(len(fotos)==cantidad, 'Revisar la distribución de '+nombre)
        print(nombre,len(fotos),'JPEG distintos y',len(archivos),'huellas distintas en total')
        hashes.update(archivos)
    return hashes

def cotejar(folder, hashes):
    for registro, archivo, check in depositos:
        datos=(folder/archivo).read_bytes()
        exigir(md5(datos).hexdigest()==check,'El ZIP difiere del registro '+registro)
        cnt=Counter()
        def examinar(contenedor):
            with ZipFile(BytesIO(contenedor)) as z:
                for k in z.infolist():
                    if k.is_dir():
                        continue
                    b=z.read(k)
                    exigir(sha256(b).digest() not in hashes, 'Hay una coincidencia exacta con material de origen')
                    cnt['archivos']+=1
                    if b.startswith(bytes.fromhex('ffd8ff')):
                        cnt['jpeg']+=1
                    if k.filename.endswith('.ipynb'):
                        cnt['cuadernos']+=1
                        exigir(not any(c.get('outputs') or c.get('attachments') for c in json.loads(b)['cells']),'Hay salidas o adjuntos')
                    if k.filename.lower().endswith(('.zip','.jar','.pt')) and b.startswith(b'PK'):
                        examinar(b)
        examinar(datos)
        with ZipFile(BytesIO(datos)) as z:
            if registro=='25067034':
                exigir('Attribution 4.0 International' in z.read('LICENSE.txt').decode('utf-8-sig'),'Licencia del depósito de datos')
                ids=set()
                for nombre,num in [('prueba',60),('ref_prueba',44)]:
                    base=PurePosixPath('datos',nombre)
                    items=z.read(str(base/'referencias.jsonl')).decode('utf-8-sig').splitlines()
                    exigir(len(items)==num,'Número inesperado de entradas')
                    for linea in items:
                        f=json.loads(linea)
                        jpg=z.read(str(base/f['archivo']))
                        exigir(sha256(jpg).hexdigest()==f['sha256'],'Referencia distinta')
                        ids.add(f['sha256'])
                exigir(len(ids)==104==cnt['jpeg'],'Número incorrecto de JPEG')
            else:
                licencia=z.read('braille-scan-1.9.1-repro.1/LICENSE')
                exigir(b'GNU AFFERO GENERAL PUBLIC LICENSE' in licencia and b'Version 3' in licencia,'Licencia del depósito de software')
                exigir(cnt['jpeg']==0 and cnt['cuadernos']==14,'Verificar ficheros')
        print('10.5281/zenodo.'+registro,'MD5 verificado',dict(cnt),'coincidencias exactas: 0')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('angelina','dsbi','zips'):
        p.add_argument(opt,type=Path)
    args=p.parse_args()
    cotejar(args.zips,fuentes(args.angelina,args.dsbi))
