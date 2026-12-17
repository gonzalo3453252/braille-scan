"""Comprobación del ingreso alternativo desde un bitmap Android sin lectura del JPEG original."""
from metrics import *
def main():
 lab=loadapk(wd/'nuevo1.log',True)
 log=(wd/'usuario2.log').read_text('utf8')
 packets=[json.loads(base64.b64decode(l.split('row=')[1],validate=True)) for l in log.splitlines() if l.startswith('INSTRUMENTATION_STATUS: row=')]
 print(len(packets))
 diffs=Counter()
 out={}
 for packet in packets:
  h=packet['sha256']
  assert h not in out and set(packet['lecturas'])==set(lab[h]['lecturas'])
  pred={}
  for k,r in packet['lecturas'].items():
   seq=[ord(c)-10240 for c in r['braille'] if 10241<=ord(c)<=10303]
   assert len(seq)==r['celdas']
   diffs[k]+=int(seq!=lab[h]['pred'][k]['tres'])
   pred[k]={'tres':seq}
  out[h]=dict(pred=pred)
 print(diffs)
 scores=summary(score(out))
 for r in scores:
  if r['grupo'] in ('total','reserva'):print(r['corpus'],r['grupo'],r['modo'],r['casos'],r['d'],r['n'],round(r['micro'],3),round(r['macro'],3))
 if len(packets)==570:
  assert set(out)==set(meta) and 'INSTRUMENTATION_RESULT: n=570' in log
  write(wd/'bitmap_metricas.csv',scores)
  write(wd/'bitmap_casos.csv',score(out))
if __name__=='__main__':main()
