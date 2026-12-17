"""Aplicación única del modelo ya fijado. Lee las imágenes históricas sin ajustar parámetros."""
from pathlib import Path
import csv,hashlib,json,argparse,time
from PIL import Image
from extraer import load,extract,code
from puntuar import probabilidad
def hash_lf(f):
    return hashlib.sha256(f.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def main(repo,root,index,frozen,out):
    assert hash_lf(frozen)=='a8aee61604730e5770b63aeefa8eac33560182262ff901c0ef3e223d4c8eecc6'
    assert hash_lf(index)=='169db969da37de185e438fb77cddcedf7d419ec697fec703bf8f28e44b5bc262'
    assert hash_lf(Path(__file__).parent/'extraer.py')=='e0be03059b722046c123e8e23fed3e7a5f3ec050eec60de69842d5e2b454fd27'
    assert hash_lf(Path(__file__).parent/'puntuar.py')=='2aa68505529271e0669e4b7b1371b55be10c8956379ed0270d96107e85da36f3'
    cfg=json.loads(frozen.read_text(encoding='utf8'))
    with index.open(encoding='utf-8-sig') as h:
        whitelist=[(r['grupo'],r['archivo']) for r in csv.DictReader(h) if r['particion']=='test']
    assert len(set(whitelist))==len(whitelist)==50
    paths={}
    sub=root/'uploaded'
    for f in sub.rglob('*'):
        if f.suffix.lower() not in {'.jpg','.png','.jpeg'}:continue
        k=code('uploaded/'+f.stem.removesuffix('.labeled')),code(f.name)
        if k in whitelist:
            assert k not in paths and f.resolve().is_relative_to(sub.resolve())
            paths[k]=f
    assert len(paths)==50
    det,cl=load(repo)
    start=time.time()
    print('Parámetros fijados y 50 identificadores verificados.',flush=True)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8',newline='') as h:
        for i,key in enumerate(whitelist):
            with Image.open(paths[key]) as f:im=f.convert('RGB')
            z=extract(im,det,cl)
            row=dict(grupo=key[0],archivo=key[1],inestabilidad=z['inestabilidad'],cajas=z['cajas'],riesgo=probabilidad(cfg,z))
            if i==0:w=csv.DictWriter(h,fieldnames=list(row),lineterminator='\n');w.writeheader()
            w.writerow(row);h.flush()
            if i==0 or (i+1)%5==0:print(i+1,'de 50',round(time.time()-start,1),'s',flush=True)
    assert hash_lf(frozen)=='a8aee61604730e5770b63aeefa8eac33560182262ff901c0ef3e223d4c8eecc6'
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Usar sin -O')
    p=argparse.ArgumentParser()
    for k in ['repo','angelina','indice','modelo','salida']:p.add_argument(k,type=Path)
    a=p.parse_args()
    main(a.repo,a.angelina,a.indice,a.modelo,a.salida)
