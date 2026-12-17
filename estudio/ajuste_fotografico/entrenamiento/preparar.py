"""Prepara copias privadas de los índices, sin descargar datos ni incluirlos en el código."""
import csv
from pathlib import Path
import json
import hashlib
from argparse import ArgumentParser
from rutas import ROOT, DEST, INITIAL, RESULTS, sha, write


def check(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def table(file):
    with (ROOT / file).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def notes_from_angelina(root):
    candidates = {}
    for group in ('books','handwritten','not_braille'):
        for rel in (root/group).glob('*.txt'):
            if rel.stem not in ('train','val','test'):
                continue
            for value in rel.read_text(encoding='utf-8-sig').splitlines():
                v = value.strip().replace(chr(92),'/')
                if not v or v.startswith('#'):
                    continue
                file = (rel.parent/v).resolve()
                check(file.is_relative_to(root), 'Ruta fuera de la carpeta solicitada')
                if file.is_file():
                    candidates[sha(file)] = file
    return candidates


def boxes(file):
    with file.with_suffix('.csv').open(encoding='utf-8-sig',newline='') as f:
        return [[float(a),float(b),float(c),float(d),int(k)]
                for a,b,c,d,k in csv.reader((line for line in f if line.strip()),delimiter=';')]


def get_data(angelina, synthetic):
    pics = notes_from_angelina(angelina)
    synth = {r['sha256']:r for r in map(json.loads,filter(str.strip,(synthetic/'referencias.jsonl').read_text(encoding='utf-8-sig').splitlines()))}
    chosen = []
    for item in table('seleccion.csv'):
        key = item['sha256']
        sim = bool(int(item['simulada']))
        if sim:
            record = synth[key]
            source = (synthetic/record['archivo']).resolve()
            check(source.is_relative_to(synthetic), 'Imagen fuera del directorio de simulaciones')
            x, y = record['ancho'], record['alto']
            ann = [[p['caja'][0]/x,p['caja'][1]/y,p['caja'][2]/x,p['caja'][3]/y,p['patron']] for p in record['anotaciones']]
        else:
            source = pics[key]
            ann = boxes(source)
        check(sha(source)==key, 'Imagen distinta de la registrada')
        annot_hash = hashlib.sha256(json.dumps(ann,separators=(',',':')).encode('utf8')).hexdigest()
        check(annot_hash==item['sha256_cajas'], 'Las anotaciones no corresponden al entrenamiento')
        chosen.append(dict(archivo=str(source),sha256_foto=key,anotaciones=ann,grupo=item['grupo'],simulada=sim))
    check(len({r['sha256_foto'] for r in chosen})==len(chosen)==304, 'Partición no válida')
    check([r['simulada'] for r in chosen]==[False]*142+[True]*162,'Orden distinto al original')
    return chosen


def prepare(a, s):
    check(not DEST.exists(), 'Use una carpeta de salida nueva para conservar los resultados existentes')
    for r in table('pesos.csv'):
        if r['etapa']!='recuperacion':
            check(sha(INITIAL/r['inicial'])==r['sha256_inicial'], 'Peso inicial distinto del original')
    records = get_data(a.resolve(),s.resolve())
    RESULTS.mkdir(parents=True,exist_ok=False)
    write(DEST/'corpus.json',dict(train=records[:142]))
    write(RESULTS/'entrenamiento_corpus.json',records)
    print('Se verificaron los 6 pesos de partida y los 304 pares de huellas de imágenes y anotaciones.')


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('angelina',type=Path,help='Directorio que contiene books, handwritten y not_braille')
    p.add_argument('sinteticas',type=Path,help='Directorio de entrenamiento que contiene referencias.jsonl')
    args=p.parse_args()
    prepare(args.angelina,args.sinteticas)
