from pathlib import Path
import json,hashlib,time
import scanner19 as o
wd=Path(__file__).parent.resolve()
inference=['scanner19.py','ib.py','det.py','dot_42.npz','dot_123.npz','dot_2026.npz','calib.json']
def digest():
 return {k:hashlib.sha256((wd/k).read_bytes()).hexdigest() for k in inference}
if __name__=='__main__':
 lock=wd/'fijado.json'
 if not lock.exists(): lock.write_text(json.dumps(dict(fecha=time.strftime('%Y-%m-%d %H:%M:%S'),huellas=digest()),indent=2))
 assert digest()==json.loads(lock.read_text())['huellas']
 o.prepare(wd)
 # Inputs are test pixels and the capture type. No target sequence or side available.
 q=[x for x in json.loads((wd/'rutas.json').read_text('utf8')) if x['particion']=='test']
 with (wd/'local.jsonl').open('x',encoding='utf8') as f:
  for x in sorted(q,key=lambda x:x['idx']):
   t=time.monotonic()
   assert x['sha']==hashlib.sha256(Path(x['path']).read_bytes()).hexdigest()
   out=o.readfile(x['path'],'celda' if x['dataset_id']=='ibero' else 'escaner')
   print(json.dumps(dict(sha256=x['sha'],pred=out,s=time.monotonic()-t)),file=f,flush=True)
