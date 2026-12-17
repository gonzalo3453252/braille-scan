"""Prueba óptica exploratoria en recortes. No se utiliza por defecto en la APK."""
from pathlib import Path
import csv,json,hashlib,sys
from collections import Counter
import numpy as np
from PIL import Image, ImageOps
import ib
def reflejar(c):
    return (c >> 3) | ((c & 7) << 3)
def banco():
    # No desambiguar entre dos signos válidos. Añadir solo reflejos ajenos al repertorio.
    letters=list(ib.letters)
    return ib.library([(c,c) for c in letters]+[(reflejar(c),c) for c in letters if reflejar(c) not in letters])
def ensayo(a,params,lib):
    outputs={}
    for seed,p in params.items():
        pts,s=ib.candidates(a,p)
        outputs[str(seed)]=int(ib.solve(pts,s,p,bank=lib))
    outputs['tres']=Counter(outputs.values()).most_common(1)[0][0]
    return outputs
def main():
    wd=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
    lib=banco()
    conf=json.loads((wd/'calib.json').read_text('utf8'))['params']
    pool=json.loads((wd/'refs.json').read_text('utf8'))
    targets=[q for q in pool if q['dataset_id']=='ibero' and q['grupo'] in ['validacion','reserva']]
    out=[]
    for q in targets:
        assert q['sha']==hashlib.sha256(Path(q['path']).read_bytes()).hexdigest()
        with Image.open(q['path']) as im:
            a=np.asarray(ImageOps.exif_transpose(im).convert('L'))
        pred=ensayo(a,conf,lib)
        base=ensayo(a,conf,ib.sets)
        ref,=q['ref']
        for s,c in pred.items():
            out.append(dict(sha256=q['sha'],grupo=q['grupo'],semilla=s,n=1,d=int(c!=ref),d_latino=int(base[s]!=ref),cambios=int(base[s]!=c),clase_n=int(ref==29)))
    for g in ['validacion','reserva']:
        for s in (*conf.keys(),'tres'):
            rows=[r for r in out if r['semilla']==s and r['grupo']==g]
            print(g,s,len(rows),sum(r['d_latino']for r in rows),sum(r['d']for r in rows),sum(r['cambios']for r in rows),sum(r['d'] for r in rows if r['clase_n']))
    with Path('simetria.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
if __name__=='__main__':main()
