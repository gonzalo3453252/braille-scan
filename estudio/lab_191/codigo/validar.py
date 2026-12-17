from metrics import *
from locked import digest
import zipfile,io
def checkapk(a,b):
 def sig(x):return hashlib.sha256(x).hexdigest()
 def contents(p):
  with zipfile.ZipFile(p) as z:
   assert z.testzip() is None
   for file in z.infolist():
    assert 'externa191.zip' not in file.filename and 'refs.json' not in file.filename
    if file.file_size in sizes: assert sig(z.read(file)) not in meta
   with zipfile.ZipFile(io.BytesIO(z.read('assets/ocr_modelos_19.zip'))) as model:
    return {n:sig(model.read(n)) for n in model.namelist()}
 sizes={Path(x['path']).stat().st_size for x in meta.values()}
 old=contents(a);new=contents(b)
 assert all(new[k]==v for k,v in old.items())
 assert set(new)-set(old)=={'dot_42.npz','dot_123.npz','dot_2026.npz','calib.json'}
 assert all(new[k]==digest()[k] for k in set(new)-set(old))
 print(len(old),'recursos intactos,',sum(k.endswith('.onnx') for k in old),'ONNX, 4 nuevos activos verificados')
 for path in (a,b):print(path.name,hashlib.file_digest(path.open('rb'),'sha256').hexdigest())
def main():
 assert digest()==json.loads((wd/'fijado.json').read_text())['huellas']
 lab=loadapk(wd/'nuevo1.log',True);pc=loadpc()
 assert set(lab)==set(pc)==set(meta) and len(meta)==570
 assert 'INSTRUMENTATION_RESULT: n=570' in (wd/'nuevo1.log').read_text('utf8')
 assert not any(x.get('orden_distinto',False)for x in meta.values())
 count=Counter()
 for h,q in lab.items():
  modes={'celda','canonico'} if meta[h]['side']=='celda' else {'frente','reverso'}
  assert set(q['lecturas'])==set(q['pred'])==modes
  for mode in modes:
   s=q['lecturas'][mode];p=q['pred'][mode]
   assert set(p)==set(keys)
   assert [ord(c)-10240 for c in s['braille'] if 10241<=ord(c)<=10303]==p['tres']
   assert len(p['tres'])==s['celdas']
   for arm in keys:count[mode,arm]+=(p[arm]!=pc[h]['pred'][mode][arm])
 print(len(lab),'entradas con salida braille de la APK verificada')
 print('Diferencias PC frente a Android',sum(count.values()),'de',len(lab)*8)
 print({str(k):v for k,v in count.items() if v})
 if len(sys.argv)==3:checkapk(Path(sys.argv[1]),Path(sys.argv[2]))
if __name__=='__main__':main()
