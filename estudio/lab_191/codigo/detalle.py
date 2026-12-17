from metrics import *
def main():
 lab=loadapk(wd/'nuevo1.log',True)
 letters="abcdefghijklmnopqrstuvwxyzñ"
 from ib import letters as values
 classes=dict(zip(values,letters))
 out=[]
 for c in sorted({q['ref'][0]for q in meta.values()if q['side']=='celda'}):
  ids=[h for h,q in meta.items() if q['side']=='celda' and q['ref']==[c]]
  for p in ('canonico','celda'):
   for s in keys:
    counts=Counter(tuple(lab[h]['pred'][p][s]) for h in ids)
    ok=counts[c,]
    assert all(len(k)==1 for k in counts)
    out.append(dict(clase=classes[c],patron=c,modo=p,semilla=s,n=len(ids),correctas=ok,errores=len(ids)-ok,CER=100*(len(ids)-ok)/len(ids),confusiones=' / '.join(f'{classes[k[0]]} ({v})'for k,v in counts.items()if k!=(c,))))
 write(wd/'clases_ibero.csv',out)
 ds=[]
 for r in score(lab):
  if r['modo']!='cara_solicitada' or r['semilla']!='tres' or r['grupo']!='reserva':continue
  r=dict(r)
  r['CER']=100*r['d']/r['n']
  r['pagina']=hashlib.sha256(('dsbi|'+meta[r['sha256']]['page']).encode()).hexdigest()[:20]
  ds.append(r)
 write(wd/'reserva_dsbi.csv',sorted(ds,key=lambda x:-x['CER']))
 print([(q['modo'],q['clase'],q['n'],q['errores'],q['confusiones']) for q in out if q['semilla']=='tres'and q['errores']])
if __name__=='__main__':main()
