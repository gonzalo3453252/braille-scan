"""Combina únicamente paquetes completos de las sesiones reales y distingue los reintentos."""
from metrics import *
import os,time
def collect():
 rows={};lines=[];audit=[];conflicts=[]
 for log in [wd/'inicial.log',*sorted(wd.glob('grupo??.log'))]:
  if not log.is_file():continue
  s=log.read_text('utf-8-sig').splitlines()
  for j,line in enumerate(s):
   if not line.startswith('INSTRUMENTATION_STATUS: row=') or j+1==len(s):continue
   if s[j+1]!='INSTRUMENTATION_STATUS_CODE: 1':continue
   p=json.loads(base64.b64decode(line.split('row=')[1],validate=True))
   h=p['sha256'];assert h in meta and p['motor']=='rescate-franjas-android-1.9.1' and p['semillas']==[42,123,2026]
   same=h not in rows or rows[h]['lecturas']==p['lecturas']
   audit.append(dict(sesion=log.stem,sha256=h,indice=meta[h]['idx'],primera=int(h not in rows),coincide=int(same)))
   if h in rows:
    if not same:conflicts.append(h)
    continue
   rows[h]=p
   lines.extend([line,s[j+1]])
 if not rows:raise RuntimeError('No se hallaron lecturas')
 out=wd/'original.log'
 tmp=wd/'unificar.tmp'
 tmp.write_text('\n'.join(lines)+'\n','utf8')
 os.replace(tmp,out)
 write(wd/'registro_sesiones.csv',audit)
 missing=sorted(q['idx'] for h,q in meta.items() if h not in rows)
 if conflicts:print('Diferencias en reintentos',len(conflicts),flush=True)
 return missing
if __name__=='__main__':print('Pendientes',len(collect()))
