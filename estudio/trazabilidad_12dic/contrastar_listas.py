"""Cruza las listas de los autores con las particiones de Braille Scan y de Stellenbosch.
La tabla de W. van der Linden (2025), https://doi.org/10.5281/zenodo.17453802,
se distribuye bajo CC BY 4.0. Se normaliza el separador de directorios, se
seudonimizan los identificadores y se añaden las particiones de los otros dos estudios.
No se necesitan los JPEG ni las anotaciones.
"""
from pathlib import Path
import argparse
import csv
import hashlib
from collections import Counter

HERE = Path(__file__).resolve().parent

def codigo(corpus, texto):
    return hashlib.sha256(f'{corpus}|{texto}'.encode('utf-8')).hexdigest()[:20]

def listas(folder, nombres):
    mapping = {}
    for nombre in nombres:
        ruta = folder / nombre
        for linea in ruta.read_text(encoding='utf-8-sig').splitlines():
            if not linea.strip():
                continue
            ref = (Path(nombre).parent / linea.strip().replace(chr(92),'/')).as_posix()
            if ref in mapping:
                raise ValueError('La lista de origen contiene un duplicado')
            mapping[ref] = ruta.stem
    return mapping

def indexar(filas, corpus):
    return {(d['documento'],d['archivo']):d['particion'] for d in filas if d['corpus']==corpus}

def main(ang, dsbi, tsv, destino):
    with (HERE/'particiones.csv').open(encoding='utf-8-sig',newline='') as f:
        filas=list(csv.DictReader(f))
    bruto=tsv.read_bytes()
    if hashlib.md5(bruto).hexdigest()!='eeb7209badd72b93a2ba0995787f2dd7':
        raise ValueError('La huella de la tabla no coincide con el archivo registrado por Zenodo')
    listas_su=[[x.strip() for x in s.split('|')] for s in bruto.decode('utf-8-sig').splitlines()[1:] if s.strip()]
    su={row[0].replace(chr(92),'/')+'/'+row[1]:row[-1] for row in listas_su}
    orig=listas(ang,['books/train.txt','books/val.txt','handwritten/train.txt',
                      'handwritten/val.txt','not_braille/train.txt','uploaded/test.txt'])
    normal={'train':'train','test':'test','validate':'val'}
    if not (len(su)==len(listas_su)==290 and len(orig)==334 and set(su)=={k for k in orig if not k.startswith('not_braille/')}):
        raise ValueError('Las listas de origen no corresponden a las revisiones verificadas')
    indice_angelina=indexar(filas,'angelina')
    result=[]
    for ref,split in sorted(orig.items()):
        nombre=Path(ref).name
        posibles=[k for k in indice_angelina if k[1]==codigo('angelina',nombre)]
        if len(posibles)>1:
            grupo=Path(ref).parent.as_posix()
            if ref.startswith('handwritten/'):
                grupo='handwritten/'+Path(nombre).stem.removesuffix('.labeled')
            posibles=[k for k in posibles if k[0]==codigo('angelina',grupo)]
        if len(posibles)!=1:
            raise ValueError('No se pudo vincular la entrada de Angelina de forma unívoca')
        k=posibles[0]
        result.append(['angelina',k[0],k[1],split,indice_angelina[k],normal[su[ref]] if ref in su else ''])
    assert len(indice_angelina)==len(set((x[1],x[2]) for x in result))==334
    assert Counter((x[3],x[4]) for x in result)=={('train','train'):199,('val','train'):37,('train','val'):36,('val','val'):12,('test','test'):50}
    assert Counter(x[5] for x in result if x[4]=='test')=={'train':40,'val':5,'test':5}
    print('Angelina, partición del autor frente a la local',Counter((x[3],x[4]) for x in result))
    print('Stellenbosch frente a Braille Scan',Counter((x[5],x[4]) for x in result))
    ds=listas(dsbi,['train.txt','test.txt'])
    ib=indexar(filas,'dsbi')
    used=set()
    for ref,split in sorted(ds.items()):
        doc=codigo('dsbi',Path(ref).parent.as_posix())
        for cara in ('recto','verso'):
            nombre=codigo('dsbi',Path(ref).stem+'+'+cara+'.jpg')
            if (doc,nombre) in ib:
                used.add(ref)
                result.append(['dsbi',doc,nombre,split,ib[doc,nombre],''])
    assert len(ds)==len(used)==114 and len(ib)==133 and len(result)==467
    assert Counter(ds.values())=={'train':26,'test':88} and set(ib.values())=={'test'}
    assert len({tuple(x[:3]) for x in result})==467
    print('DSBI, páginas originales',Counter(ds.values()),'caras de evaluación',len(ib))
    with destino.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['corpus','documento','archivo','particion_autor','braille_scan','stellenbosch'])
        w.writerows(result)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ['angelina','dsbi','tabla_su','salida']:
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    main(args.angelina,args.dsbi,args.tabla_su,args.salida)
