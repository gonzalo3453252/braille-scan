"""Ablación local en la APK 1.9. Las etiquetas no se entregan al lector."""
import sys, io, builtins, os, threading, types, json, zipfile, marshal, hashlib, re
from collections import Counter
from importlib.util import MAGIC_NUMBER
import numpy as np
import lector_android as base
import v5_visual, ort_android

memo = threading.local()
versions = {}
seeds = (42, 123, 2026)
real_ort = ort_android.Session.__call__
real_v5 = v5_visual.VisualV5.infer_cells

def tracked(self, x):
    memo.calls[self.name] += 1
    match = re.search(r'_(42|123|2026)\.onnx$', self.name)
    if match:
        ident = match.group(1)
        if memo.arm != 'all' and ident != memo.arm:
            raise ValueError('Se llamó otro modelo en el brazo individual '+self.name)
        memo.seen.add(int(ident))
    # Compartir únicamente tensores idénticos en la misma página.
    if self.name=='braillescan_v5.onnx' or x.nbytes > 26000000:
        return real_ort(self,x)
    key=(self.name,x.shape,x.dtype.str,hashlib.sha256(np.ascontiguousarray(x)).digest())
    if key in memo.saved:
        memo.hits+=1
        return memo.saved[key].copy()
    y=real_ort(self,x)
    if memo.used+y.nbytes<105000000:
        memo.saved[key]=y.copy()
        memo.used+=y.nbytes
    return y

def fixed_v5(self,pixels,width=1536):
    key=(width,pixels.shape,hashlib.sha256(np.ascontiguousarray(pixels)).digest())
    if key not in memo.v5:
        memo.v5[key]=real_v5(self,pixels,width).copy()
    return memo.v5[key].copy()

def one_seed(source,seed):
    # Copias aisladas de módulos de la misma APK. Los modelos de una sola
    # versión, V5 y los umbrales se mantienen. El conjunto unitario solo vota una vez.
    scope={}
    key=str(seed)
    class Config:
        @staticmethod
        def loads(s,*args,**kwargs):
            data=json.loads(s,*args,**kwargs)
            if isinstance(data,dict):
                if 'semillas' in data: data['semillas']=[seed]
                if 'semilla_general' in data: data['semilla_general']='conjunto'
            return data
        def __getattr__(self,attr):
            return getattr(json,attr)
    config=Config()
    custom=set('lector_fotos ejecutar_fotos ejecutar_recuperacion ejecutar_relectura lector_android lectura_geometrica deteccion_por_franjas deteccion_regional refuerzo_foto verificar_celdas revision_regional rescate_reticula ejecutar_seis ejecutar_relieve_tinta motor_centros'.split())
    def specialize(co,name):
        def edit(v):
            if isinstance(v,types.CodeType): return specialize(v,name)
            if name=='lector_fotos' and v==seeds: return (seed,)
            if name=='verificar_celdas' and v==('42','123','2026'): return (key,)
            if name in ('rescate_reticula','revision_regional') and v==('conjunto','42','123','2026'): return ('conjunto',)
            return v
        return co.replace(co_consts=tuple(edit(v) for v in co.co_consts))
    def include(name,globals=None,locals=None,fromlist=(),level=0):
        if name=='json':return config
        if name not in custom:return builtins.__import__(name,globals,locals,fromlist,level)
        if name in scope:return scope[name]
        m=types.ModuleType(name)
        scope[name]=m
        m.__file__=name+'.py'
        m.__dict__['__builtins__']=dict(vars(builtins),__import__=include)
        exec(specialize(source[name],name),m.__dict__)
        if name=='lectura_geometrica':
            # El bucle recorre ('conjunto', *SEEDS). Con un solo modelo no se duplica su voto.
            m.SEEDS=()
        return m
    m=include('lector_android')
    m.folder=base.folder
    for name in sorted(custom):include(name)
    if m.SEEDS!=(seed,) or scope['lector_fotos'].KEYS!=('conjunto',key):
        raise RuntimeError('Selección de modelo')
    return m

def start(apk,arms):
    with zipfile.ZipFile(apk) as z:
        payload=z.read('assets/chaquopy/app.imy')
    source={}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        for n in z.namelist():
            if not n.endswith('.pyc'):continue
            raw=z.read(n)
            if raw[:4]!=MAGIC_NUMBER:raise ValueError(n)
            source[n[:-4]]=marshal.loads(raw[16:])
    for name in arms.split(','):
        versions[name]=base if name=='all' else one_seed(source,int(name))
    ort_android.Session.__call__=tracked
    v5_visual.VisualV5.infer_cells=fixed_v5
    if tuple(base.SEEDS)!=seeds: raise RuntimeError('Modelo original')
    return json.dumps([list(versions),hashlib.sha256(payload).hexdigest()])
def run(path,digest):
    memo.v5={}; memo.saved={};memo.used=0
    result={'sha256':digest,'arms':{}}
    try:
        for arm,reader in versions.items():
            memo.arm=arm; memo.seen=set();memo.calls=Counter();memo.hits=0
            row=json.loads(reader.read_file(path,'ambos'))
            if row['sha256']!=digest or row['motor']!='rescate-franjas-android-1.9':
                raise ValueError('APK or input')
            if set(row['semillas'])!=memo.seen:raise ValueError('Modelos '+str(memo.seen))
            row.update(redes=dict(memo.calls),cache=memo.hits)
            result['arms'][arm]=row
        return json.dumps(result,ensure_ascii=False)
    finally:
        memo.saved.clear();memo.v5.clear()

base.study_start=start
base.study_run=run
