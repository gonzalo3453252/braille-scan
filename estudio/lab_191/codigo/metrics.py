from pathlib import Path
import json,base64,sys,hashlib,csv
from collections import Counter
from statistics import mean
from rapidfuzz.distance import Levenshtein as L
wd=Path(__file__).resolve().parent
data=json.loads((wd/'refs.json').read_text('utf8'))
meta={q['sha']:q for q in data if q['particion']=='test'}
keys=['42','123','2026','tres']
def loadapk(log,improved=False):
 lines=log.read_text('utf-8-sig').splitlines()
 rows={}
 for j,line in enumerate(lines):
  if not line.startswith("INSTRUMENTATION_STATUS: row=") or j+1==len(lines):continue
  assert lines[j+1]=='INSTRUMENTATION_STATUS_CODE: 1'
  packet=json.loads(base64.b64decode(line.split('row=')[1],validate=True))
  sha=packet['sha256'];assert sha in meta and sha not in rows
  if not improved:
   assert packet['motor']=='rescate-franjas-android-1.9.1' and packet['semillas']==[42,123,2026]
   pred={}
   for k in ('general','doble-cara'):
    seq=[ord(u)-10240 for u in packet['lecturas'][k]['braille'] if 10241<=ord(u)<=10303]
    assert len(seq)==packet['lecturas'][k]['celdas']
    pred[k]={'tres':seq}
   packet['pred']=pred
  else:assert packet['motor']=='191-experimental' and packet['semillas']==[42,123,2026]
  rows[sha]=packet
 return rows
def loadpc():
 return {q['sha256']:q for q in map(json.loads,(wd/'local.jsonl').read_text().splitlines())}
def score(pred):
 result=[]
 for h,pack in pred.items():
  q=meta[h]
  for profile,values in pack['pred'].items():
   if profile in ('frente','reverso'):
    active=(q['side']=='recto')==(profile=='frente')
    if profile=='reverso' and not active:continue
    profiles=['cara_solicitada'] if active else []
    if profile=='frente':profiles.append('solo_frente')
   else:profiles=[profile]
   for s,p in values.items():
    r=q['ref']
    assert all(1<=c<=63 for c in p)
    op=Counter(x.tag for x in L.editops(r,p))
    for mode in profiles:
     result.append(dict(sha256=h,corpus=q['dataset_id'],grupo=q['grupo'],cara=q['side'],modo=mode,semilla=s,n=len(r),salida=len(p),d=sum(op.values()),sust=op['replace'],omi=op['delete'],ins=op['insert']))
 return result
def summary(rows):
 res=[]
 for n in ['dsbi','ibero']:
  d=[q for q in rows if q['corpus']==n]
  for cohort in ['total','reserva','desarrollo','recto','verso','reserva_recto','reserva_verso'] if n=='dsbi' else ['total']:
   sub=[q for q in d if cohort=='total' or cohort==q['grupo'] or cohort==q['cara'] or cohort==q['grupo']+'_'+q['cara']]
   for mode in sorted({x['modo'] for x in sub}):
    for s in keys:
     u=[q for q in sub if q['modo']==mode and q['semilla']==s]
     if not u:continue
     agg={k:sum(q[k]for q in u)for k in ['n','salida','d','sust','omi','ins']}
     res.append(dict(corpus=n,grupo=cohort,modo=mode,semilla=s,casos=len(u),micro=100*agg['d']/agg['n'],macro=100*mean(q['d']/q['n'] for q in u),hasta5=sum(20*q['d']<=q['n'] for q in u),vacias=sum(not q['salida'] for q in u),**agg))
 return res
def write(path,rows):
 with path.open('w',encoding='utf8',newline='') as f:
  c=csv.DictWriter(f,fieldnames=list(rows[0]));c.writeheader();c.writerows(rows)
if __name__=='__main__':
 m=sys.argv[1] if len(sys.argv)>1 else 'local'
 pred=loadpc() if m=='local' else loadapk(wd/(m+'.log'),m.startswith('nuevo'))
 print(len(pred),'procesados')
 rows=score(pred);agg=summary(rows)
 for r in agg:
  if r['grupo'] not in ['total','reserva','reserva_recto','reserva_verso'] or (r['semilla']!='tres' and r['grupo']!='total'):continue
  print(*(r[k] for k in ['corpus','grupo','modo','semilla','casos']),*(round(r[k],3) for k in ['micro','macro','d','n','omi','ins','hasta5']))
 if len(pred)==570:
  write(wd/(m+'_casos.csv'),rows)
  write(wd/(m+'_metricas.csv'),agg)
