"""Preparar en local los datos que ya obran en poder del investigador."""
import hashlib,json,csv,sys,zipfile,ast,re
from pathlib import Path
from PIL import Image
from ib import letters
from collections import Counter
here=Path(__file__).resolve().parent
def sequence(path,co,names):
    if co=='ibero':
        lab=(path.parent.parent/'labels'/(path.stem+'.txt')).read_text('utf8')
        c=names[int(lab.split()[0])]
        return [letters['abcdefghijklmnopqrstuvwxyz'.index(c)]]
    lines=[s for s in path.with_suffix('.txt').read_text().splitlines()if s.strip()]
    codes=[]
    for ln in lines[3:]:
        row,col,*bits=map(int,re.split(r'[,\s]+',ln.strip(' ,\t')))
        v=sum(b<<i for i,b in enumerate(bits))
        if v:codes.append((row,col,v))
    return [v for _,_,v in sorted(codes)]
def main():
    ds=Path(sys.argv[1]).resolve()
    ib=Path(sys.argv[2]).resolve()
    names=ast.literal_eval(next(q for q in (ib/'data.yaml').read_text('utf8').splitlines()if q.startswith('names:')).split(':',1)[1])
    records=list(csv.DictReader((here.parent/'datos/particiones.csv').open(encoding='utf8')))
    pending={r['archivo_id']:r['sha256'] for r in records}
    paths={}
    for base in [ds/'data',ib]:
        for p in base.rglob('*.jpg'):
            key=hashlib.sha256(p.name.encode('utf8')).hexdigest()[:20]
            if key in pending:
                h=pending[key]
                assert h==hashlib.sha256(p.read_bytes()).hexdigest()
                paths[h]=p
    if set(paths)!=set(pending.values()):raise ValueError(f'Faltan {len(set(pending.values())-set(paths))} imágenes del manifiesto.')
    rows=[]
    for r in records:
        h=r['sha256'];p=paths[h]
        with Image.open(p) as photo:size=photo.size
        c=r['corpus']
        ref=sequence(p,c,names)
        assert len(ref)==int(r['n']),(p.name,len(ref),r['n'])
        rows.append(dict(idx=int(r['indice']),sha=h,path=str(p),archivo=p.name,dims=size,ref=ref,side=r['cara'],dataset_id=c,grupo=r['grupo'],particion=r['particion'],page=r['pagina'],document_id=r['documento'],n_patrones=len(ref),orden_distinto=False))
    for n,d in [('refs',rows),('rutas',[{k:v for k,v in q.items()if k!='ref'}for q in rows])]:
        (here/(n+'.json')).write_text(json.dumps(d,ensure_ascii=False),'utf8')
    test=sorted((q for q in rows if q['particion']=='test'),key=lambda q:q['sha'])
    assert len(test)==570
    if '--android' in sys.argv:
        with zipfile.ZipFile(here/'externa.zip','x',zipfile.ZIP_STORED) as z:
            for q in test:z.write(q['path'],'real_'+q['sha']+'.jpg')
    print('Entradas verificadas',Counter((q['dataset_id'],q['grupo']) for q in rows))
if __name__=='__main__':main()
