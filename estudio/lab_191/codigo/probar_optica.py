"""Prueba exploratoria de escaneo sin distribuir pesos. Solo usar con datos propios o autorizados."""
from pathlib import Path
from collections import Counter
import csv,json,sys,hashlib
from PIL import Image,ImageOps
from rapidfuzz.distance import Levenshtein
import numpy as np
from autonomo import leer
def main():
    here=Path(__file__).resolve().parent
    ref=Path(sys.argv[1])
    rows=json.loads(ref.read_text('utf8'))
    save=Path('optica_por_cara.csv')
    with save.open('w',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames='sha256 grupo cara n salida d sust omi ins'.split())
        wr.writeheader()
        for q in rows:
            if q['dataset_id']!='dsbi' or q['particion']!='test':continue
            assert hashlib.sha256(Path(q['path']).read_bytes()).hexdigest()==q['sha']
            with Image.open(q['path']) as photo:
                a=np.asarray(ImageOps.exif_transpose(photo).convert('L'))
            v=leer(a,q['side'])
            ed=Counter(x.tag for x in Levenshtein.editops(q['ref'],v))
            wr.writerow(dict(sha256=q['sha'],grupo=q['grupo'],cara=q['side'],n=len(q['ref']),salida=len(v),d=sum(ed.values()),sust=ed['replace'],omi=ed['delete'],ins=ed['insert']))
            f.flush()
    with save.open(encoding='utf8') as f:r=list(csv.DictReader(f))
    for g in ('reserva','desarrollo'):
        sub=[q for q in r if q['grupo']==g]
        print(g,len(sub),sum(int(q['d']) for q in sub),100*sum(int(q['d']) for q in sub)/sum(int(q['n'])for q in sub),100*sum(int(q['d'])/int(q['n'])for q in sub)/len(sub),sum(20*int(q['d'])<=int(q['n']) for q in sub))
if __name__=='__main__':main()
