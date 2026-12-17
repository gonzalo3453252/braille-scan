"""Reproducir las tablas a partir de recuentos. Sólo requiere la biblioteca estándar."""
from pathlib import Path
from statistics import mean
from collections import Counter,defaultdict
import hashlib,sys,csv,json
here=Path(__file__).resolve().parent
def load(name):
    with (here/'datos'/(name+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def unique(rows):
    return {r['sha256']for r in rows}
def check_partitions(cohorts,groups):
    by_id={r['sha256']:r for r in cohorts}
    assert Counter((r['corpus'],r['uso_lab'])for r in cohorts)=={
        ('dsbi','entrenamiento'):29,('dsbi','revision'):6,('dsbi','prueba'):98,
        ('ibero','desarrollo'):154,('ibero','validacion'):81,('ibero','prueba'):437}
    assert all((r['uso_lab']=='prueba')==(r['grupo']=='reserva')for r in cohorts)
    assert set(groups['DSBI_133'])=={h for h,r in by_id.items() if r['corpus']=='dsbi'}
    assert set(groups['Ibero_437'])=={h for h,r in by_id.items() if r['corpus']=='ibero' and r['grupo']=='reserva'}
    test=set(groups['DSBI_reserva_98'])
    assert test=={h for h in groups['DSBI_133']if by_id[h]['grupo']=='reserva'}
    train=set(groups['DSBI_133'])-test
    for ids,pages,n in [(test,88,40663),(train,26,14174)]:
        assert len({by_id[h]['pagina']for h in ids})==pages
        assert sum(int(by_id[h]['n'])for h in ids)==n
    books={by_id[h]['documento']for h in train}
    assert set(groups['DSBI_libros_nuevos_50'])=={h for h in test if by_id[h]['documento']not in books}
    assert set(groups['DSBI_reserva_frentes_85'])=={h for h in test if by_id[h]['cara']=='recto'}
    blocks={r['sha256']:r['bloque']for r in load('asignacion')if r['subconjunto']=='DSBI_reserva_98'}
    assert len(set(blocks.values()))==80
    mirrors=[r for r in load('pares_espejo')if r['grupo']=='reserva']
    assert {r['verso'] for r in mirrors}==test-set(groups['DSBI_reserva_frentes_85'])
    assert all(int(r['distancia'])==0 and blocks[r['verso']]==blocks[r['frente']] for r in mirrors)
    for g in ('Ibero_sin_5_432','Ibero_sin_grupos_265'):
        assert set(groups[g])<set(groups['Ibero_437'])
    for r in load('localizacion'):
        assert r['ref']==by_id[r['sha256']]['n'] and 0<=int(r['tp'])<=min(int(r['ref']),int(r['propuestas']))
    for g,n in [('DSBI_reserva_98',40602),('Ibero_437',306)]:
        assert sum(int(r['tp'])for r in load('localizacion')if r['sha256'] in groups[g])==n
def collect():
    groups=defaultdict(list)
    for r in load('asignacion'):
        groups[r['subconjunto']].append(r['sha256'])
    for group,ids in groups.items():assert len(set(ids))==len(ids)==int(group.split('_')[-1])
    grid=defaultdict(dict)
    for e,file in [('Histórico','historicos'),('1.9.1','original_casos'),('1.9.1 Lab','nuevo1_casos'),('Bitmap','bitmap_casos'),('Óptica local','optica_por_cara'),('Simetría','simetria')]:
        for r in load(file):
            key=(e,r.get('modo',e),r.get('semilla','tres'))
            h=r['sha256'];assert h not in grid[key]
            grid[key][h]=r
            if 'sust' in r:
                assert int(r['d'])==sum(int(r[k])for k in ('omi','ins','sust'))
                assert int(r['salida'])==int(r['n'])+int(r['ins'])-int(r['omi'])
    pairs=load('registro_sesiones')
    assert sum(int(r['primera'])for r in pairs)==len(unique(pairs))==570
    assert all(int(r['coincide'])for r in pairs)
    assert set(groups['DSBI_133'])|set(groups['Ibero_437'])==unique(pairs)
    for g,k in [('DSBI_133','cara_solicitada'),('DSBI_133','solo_frente'),('Ibero_437','canonico'),('Ibero_437','celda')]:
        for h in groups[g]:
            assert grid['1.9.1 Lab',k,'tres'][h]['d']==grid['Bitmap',k,'tres'][h]['d']
    cohorts=load('particiones')
    assert len(unique(cohorts))==len(cohorts)==805
    check_partitions(cohorts,groups)
    for co in ['dsbi','ibero']:
        ex=[r for r in cohorts if r['corpus']==co]
        pages=lambda dev:{r['pagina'] for r in ex if (r['grupo']=='reserva')==dev}
        assert not pages(True)&pages(False)
    assert sum(r['grupo']=='reserva'and r['corpus']=='dsbi' for r in cohorts)==98
    assert sum(r['grupo']=='desarrollo' and r['corpus']=='dsbi'for r in cohorts)==35
    results=[]
    for g,ids in groups.items():
        for (e,m,s),a in grid.items():
            if not set(ids)<=set(a):continue
            rows=[a[h] for h in ids]
            n=sum(int(r['n'])for r in rows)
            d=sum(int(r['d'])for r in rows)
            results.append(dict(subconjunto=g,motor=e,modo=m,semilla=s,casos=len(ids),celdas=n,ediciones=d,
                micro=100*d/n,macro=100*mean(int(r['d'])/int(r['n']) for r in rows),hasta5=sum(20*int(r['d'])<=int(r['n'])for r in rows)))
    summary={(r['subconjunto'],r['motor'],r['modo'],r['semilla']):r for r in results}
    for r in load('comparacion'):
        q=summary[r['subconjunto'],r['motor'],r['modo'],r['semilla']]
        for x in ['micro','macro']:assert abs(q[x]-float(r['CER_'+x]))<1e-8
        for x in ['casos','celdas','ediciones']:assert q[x]==int(r[x])
        assert q['hasta5']==int(r['casos_hasta_5'])
    return results
def photos():
    f=here/'datos'/'regresion.csv'
    if not f.is_file():return []
    sample=load('regresion')
    assert len(sample)==160 and len(unique(sample))==110
    assert len({(r['sha256'],r['modo'])for r in sample})==160
    assert {r['sha256']for r in sample if r['grupo']=='real' and r['modo']=='general'}=={r['sha256']for r in sample if r['modo']=='doble-cara'}
    for r in sample:
        if int(r['iguales']):
            assert r['ediciones19']==r['edicionesLab']and r['salida19']==r['salidaLab']
    rows=[]
    for g,m in [('real','general'),('real','doble-cara'),('sintetica','general')]:
        a=[r for r in sample if r['grupo']==g and r['modo']==m]
        p=[r for r in a if int(r['n'])>0]
        n=sum(int(r['n']) for r in p)
        assert (len(a),len(p),n)==((50,50,13013) if g=='real' else (60,48,10649))
        for k in ('19','Lab'):
            d=sum(int(r['ediciones'+k]) for r in p)
            rows.append(dict(grupo=g,modo=m,motor=k,positivas=len(p),n=n,ediciones=d,micro=100*d/n,
                macro=100*mean(int(r['ediciones'+k])/int(r['n']) for r in p),
                negativas=len(a)-len(p),falsos=sum(int(r['n'])==0 and int(r['salida'+k])>0 for r in a),
                iguales=sum(int(r['iguales'])for r in a),lecturas=len(a)))
    return rows
def main():
    if not __debug__:raise RuntimeError('Ejecute Python sin la opción -O para verificar las tablas.')
    for line in (here/'SHA256.txt').read_text('utf8').splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest:raise ValueError(name)
    reports={'resultados':collect(),'fotografias':photos()}
    if len(sys.argv)>1:
        out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
        for name,rows in reports.items():
            if not rows:continue
            with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in reports['resultados']:
        if r['subconjunto'] not in ('DSBI_reserva_98','Ibero_437') or r['semilla']!='tres' or r['motor']=='Bitmap':continue
        print(r['subconjunto'],r['motor'],r['modo'],r['ediciones'],r['celdas'],'%.4f %.4f'%(r['micro'],r['macro']))
    for r in reports['fotografias']:
        if r['motor']=='Lab':print(r['grupo'],r['modo'],r['iguales'],r['lecturas'],'%.4f %.4f'%(r['micro'],r['macro']))
    print('Verificación correcta. Se recalcularon los CER sin imágenes.')
if __name__=='__main__':main()
