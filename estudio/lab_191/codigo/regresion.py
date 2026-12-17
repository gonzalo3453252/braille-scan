"""Compara los registros privados del emulador sin exportar transcripciones ni fotografías."""
import sys,csv,base64,hashlib,json
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
from collections import Counter
from statistics import mean
def packets(path):
    lines=Path(path).read_text('utf-8-sig').splitlines()
    rows={}
    for i,line in enumerate(lines[:-1]):
        if not line.startswith('INSTRUMENTATION_STATUS: row=') or lines[i+1]!='INSTRUMENTATION_STATUS_CODE: 1':continue
        p=json.loads(base64.b64decode(line.split('row=')[1],validate=True))
        assert p['semillas']==[42,123,2026]
        assert p['sha256'] not in rows
        rows[p['sha256']]=p
    return rows
def seq(r):
    t=''.join(c for c in r['braille'] if '\u2801'<=c<='\u283f')
    assert len(t)==r['celdas']
    return t
def main():
    before=packets(sys.argv[1]);after={}
    for name in sys.argv[4:]:
        for k,x in packets(name).items():
            if k in after:assert after[k]['lecturas']==x['lecturas']
            after[k]=x
    assert len(before)==110 and set(after)<=set(before)
    ref={q['sha256_foto']:q['referencia_celdas'] for q in json.loads(Path(sys.argv[2]).read_text('utf-8-sig'))}
    ref.update({q['sha256']:q['referencia_celdas'] for q in map(json.loads,Path(sys.argv[3]).read_text('utf-8-sig').splitlines())})
    assert set(ref)==set(before)
    out=[]
    for sha,q in sorted(after.items()):
        a=before[sha]
        assert a['motor']=='rescate-franjas-android-1.9' and q['motor']=='rescate-franjas-android-1.9.1'
        assert set(a['lecturas'])==set(q['lecturas'])
        g=a['grupo']
        assert set(q['lecturas'])==({'general','doble-cara'} if g=='real' else {'general'})
        for m,b in q['lecturas'].items():
            base=seq(a['lecturas'][m]);new=seq(b)
            r=ref[sha]
            out.append(dict(sha256=sha,grupo=g,modo=m,n=len(r),salida19=len(base),salidaLab=len(new),ediciones19=L.distance(r,base),edicionesLab=L.distance(r,new),iguales=int(base==new)))
    print('Imágenes',len(after), 'Lecturas',len(out))
    for g,m in [('real','general'),('real','doble-cara'),('sintetica','general')]:
        r=[x for x in out if x['grupo']==g and x['modo']==m]
        pos=[x for x in r if x['n']]
        if not pos:continue
        print(g,m,'n',len(r),'iguales',sum(x['iguales']for x in r),'controles',len(r)-len(pos),'falsos',sum(not x['n'] and x['salidaLab']>0 for x in r))
        for col in ['ediciones19','edicionesLab']:
            d=sum(x[col]for x in pos)
            print(col,d,100*d/sum(x['n']for x in pos),100*mean(x[col]/x['n']for x in pos))
    if len(after)==110:
        assert len(out)==160
        with Path('regresion.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
