"""Audita los resultados de la instrumentación. Solo escribe agregados y recuentos seudonimizados."""
from pathlib import Path
import csv, json, sys, hashlib, base64, re, zipfile, argparse
from collections import Counter
from statistics import mean
from datetime import datetime

from rapidfuzz.distance import Levenshtein
ENG='rescate-franjas-android-1.9'
MODES=['general','doble-cara']
SEEDS={'42':[42],'123':[123],'2026':[2026],'all':[42,123,2026]}

def read_log(path):
    lines=path.read_text('utf-8-sig').splitlines()
    rows=[json.loads(base64.b64decode(x.split('row=')[1],validate=True))
          for x,s in zip(lines,lines[1:]) if x.startswith('INSTRUMENTATION_STATUS: row=')
          and s=='INSTRUMENTATION_STATUS_CODE: 1']
    return rows,'INSTRUMENTATION_CODE: -1' in lines

def observed(t,mode):
    s=''.join(c for c in t['lecturas'][mode]['braille'] if '\u2801'<=c<='\u283f')
    assert len(s)==t['lecturas'][mode]['celdas']
    return s

def records(files,partial=False):
    refs={a['sha256_foto']:a['referencia_celdas'] for a in json.loads(MANIFEST.read_text('utf8'))}
    assert len(refs)==50 and sum(map(len,refs.values()))==13013
    with zipfile.ZipFile(DATA) as z:
        assert {hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.startswith('real_')}==set(refs)
    history,ok=read_log(OLD)
    assert ok
    history={a['sha256']:a for a in history if a['grupo']=='real'}
    assert history.keys()==refs.keys()
    photos={}
    for f in files:
        rows,ok=read_log(f)
        assert ok or partial, f
        for a in rows:
            h=a['sha256']
            assert h in refs and h not in photos and a['arms'].keys()==SEEDS.keys()
            photos[h]=a['arms']
    assert partial or photos.keys()==refs.keys()
    sequence=sorted(refs)
    status=Counter()
    output=[]
    for h,data in sorted(photos.items()):
        ref=refs[h]
        for arm,expect in SEEDS.items():
            measures=data[arm]
            assert measures['motor']==ENG and measures['sha256']==h
            assert measures['semillas']==expect and set(measures['lecturas'])==set(MODES)
            used={int(m[1]) for name,count in measures['redes'].items() if count>0 and (m:=re.search(r'_(42|123|2026)\.onnx$',name))}
            assert used==set(expect)
            for mode in MODES:
                s=observed(measures,mode)
                ops=Levenshtein.editops(ref,s)
                assert len(ops)==Levenshtein.distance(ref,s)
                counts=Counter(x.tag for x in ops)
                if arm=='all':
                    hs=observed(history[h],mode)
                    status[mode]+=int(hs==s)
                output.append(dict(sha256_foto=h,modo=mode,semillas='+'.join(map(str,expect)),
                              celdas=len(ref),leidas=len(s),ediciones=len(ops),omisiones=counts['delete'],
                              sustituciones=counts['replace'],inserciones=counts['insert'],
                              dentro_5=int(20*len(ops)<=len(ref)),igual_19_archivado=int(hs==s) if arm=='all' else ''))
    return output,len(photos),dict(status)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('logs',nargs='+',type=Path)
    parser.add_argument('--parcial',action='store_true')
    for key in ('historico','referencias','imagenes','salida'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    OLD,MANIFEST,DATA,TARGET=args.historico,args.referencias,args.imagenes,args.salida
    TARGET.mkdir(exist_ok=True,parents=True)
    rows,n,status=records(args.logs,args.parcial)
    print(datetime.now().isoformat(timespec='seconds'),n,'fotos. Coincidencia de secuencias con 1.9',status,flush=True)
    for mode in MODES:
        for arm,expected in SEEDS.items():
            pool=[r for r in rows if r['modo']==mode and r['semillas']=='+'.join(map(str,expected))]
            if not pool:continue
            count=sum(r['ediciones'] for r in pool)
            print(mode,arm,count,round(100*count/sum(r['celdas'] for r in pool),5),round(100*mean(r['ediciones']/r['celdas'] for r in pool),5),sum(r['dentro_5'] for r in pool))
    if not args.parcial:
        assert len(rows)==400
        with (TARGET/'por_foto.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)
