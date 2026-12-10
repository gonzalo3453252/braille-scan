"""BrailleScan-R v5. Grouped development, selective visual recognition, external DSBI.
No human/Spanish transcript or real recapture claim. Derived from project v4 + own extensions.
"""
from pathlib import Path
from collections import Counter, defaultdict
import json, hashlib, subprocess, shutil, time, random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from dataset import get_samples, tile_ranges
from reading import Cell, rows_from_cells, reconstruct_unicode
from scipy.optimize import linear_sum_assignment

SEED=42; TILE=512; WIDTH=1536; OVERLAP=.35; IMGSZ=768; CONF=.20; TAU=.05
ANG_COMMIT='e13038d483bb58e17046d640e078dc4768276e9b'

def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rgb(p):
    with Image.open(p) as im:return im.convert('RGB')
def clone(url,dest,commit=None):
    dest=Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','--depth','1',url,str(dest)],check=True)
    if commit:
        subprocess.run(['git','-C',str(dest),'fetch','--depth','1','origin',commit],check=True)
        subprocess.run(['git','-C',str(dest),'checkout','--detach',commit],check=True)
    return subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()

def group_id(rel):
    a=Path(rel).parts
    if a[0]=='books' and a[1].startswith('mdd'):return 'books/mdd' # paired cameras
    if a[0] in ('books','handwritten') and a[1]=='uploaded':return 'development/uploaded'
    return '/'.join(a[:2])

def partition(repo,out):
    repo=Path(repo);original=get_samples(repo);assert [len(original[x]) for x in ('train','val','test')]==[235,49,50]
    splits={x:[] for x in ['train','val','calibration','test']};seen={};audit=[];hashes=[]
    # Fixed prior to training; all images from mdd kept together.
    val={'books/telefon','development/uploaded'}
    cal={'books/chudo_derevo_redmi','books/ola','handwritten/kov'}
    for old,ss in original.items():
        for s in ss:
            rel=s['path'].relative_to(repo.resolve()).as_posix();group=group_id(rel)
            split='test' if old=='test' else 'val' if group in val else 'calibration' if group in cal else 'train'
            im=rgb(s['path']);h=hashlib.sha256(im.tobytes()).hexdigest()
            if h in seen and seen[h]!=split:raise ValueError(f'Exact cross-split duplicate: {rel}')
            seen[h]=split
            s={**s,'group':group,'relative':rel,'split':split};splits[split].append(s)
            gray=np.asarray(im.convert('L').resize((9,8)),dtype=np.int16);bits=(gray[:,1:]>gray[:,:-1]).flatten();dh=int(''.join('1' if x else '0' for x in bits),2)
            hashes.append((rel,split,dh));audit.append(dict(path=rel,group=group,split=split,rgb_sha256=h,annotation_sha256=hashlib.sha256(json.dumps(s['boxes']).encode()).hexdigest(),cells=len(s['boxes'])))
    suspect=[dict(a=a,b=b,distance=(ha^hb).bit_count()) for i,(a,sa,ha) in enumerate(hashes) for b,sb,hb in hashes[i+1:] if sa!=sb and (ha^hb).bit_count()<=4]
    groups={k:sorted({s['group'] for s in v}) for k,v in splits.items()}
    assert all(not(set(groups[a])&set(groups[b])) for i,a in enumerate(groups) for b in list(groups)[i+1:])
    save(out,dict(counts={k:len(v) for k,v in splits.items()},groups=groups,pages=audit,near_duplicate_candidates=suspect,warning='Groups inferred from folders, not verified physical documents; dHash candidates need review. Official test historically inspected.'))
    return splits

def resize(im,width=WIDTH):
    return im.resize((width,max(1,round(im.height*width/im.width))),Image.Resampling.LANCZOS)

def prepare(splits,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);counts=Counter();classes=Counter();inputs=[]
    for split in ['train','val']:
        for sub in ['images','labels']:(out/sub/split).mkdir(parents=True,exist_ok=True)
        for s in splits[split]:
            inputs.append(dict(split=split,name=s['name'],sha256=sha(s['path']),annotation_sha256=hashlib.sha256(json.dumps(s['boxes']).encode()).hexdigest(),max_tiles=s.get('max_tiles')))
            im=resize(rgb(s['path']));w,h=im.size
            boxes=np.asarray([(a*w,b*h,c*w,d*h,k) for a,b,c,d,k in s['boxes']],dtype=float).reshape(-1,5)
            positions=[(j,i,y0,y1,x0,x1) for j,(y0,y1) in enumerate(tile_ranges(h,TILE,OVERLAP)) for i,(x0,x1) in enumerate(tile_ranges(w,TILE,OVERLAP))]
            limit=s.get('max_tiles',len(positions))
            if len(positions)>limit:
                indices=np.linspace(0,len(positions)-1,limit,dtype=int)
                positions=[positions[k] for k in indices]
            for j,i,y0,y1,x0,x1 in positions:
                    patch=Image.new('RGB',(TILE,TILE),(230,230,230));patch.paste(im.crop((x0,y0,x1,y1)))
                    lines=[];partial=[]
                    for a,b,c,d,k in boxes:
                        l,t,r,z=max(a,x0),max(b,y0),min(c,x1),min(d,y1)
                        if r<=l or z<=t:continue
                        frac=(r-l)*(z-t)/((c-a)*(d-b))
                        if frac<.90:partial.append((l-x0,t-y0,r-x0,z-y0));continue
                        lines.append(f'{int(k)-1} {((l+r)/2-x0)/TILE:.8f} {((t+z)/2-y0)/TILE:.8f} {(r-l)/TILE:.8f} {(z-t)/TILE:.8f}')
                        if split=='train':classes[int(k)]+=1
                    # Preserve full labels; neutralize only excluded edge fragments in training/val tiles.
                    from PIL import ImageDraw
                    draw=ImageDraw.Draw(patch);color=tuple(np.median(np.asarray(patch),axis=(0,1)).astype(int))
                    for rect in partial:draw.rectangle(rect,fill=color)
                    counts['masked_partial']+=len(partial)
                    name=f'{s["name"]}_{j}_{i}';patch.save(out/'images'/split/(name+'.jpg'),quality=94);(out/'labels'/split/(name+'.txt')).write_text('\n'.join(lines));counts[split]+=1;counts[f"source_{s.get('source','angelina')}_{split}"]+=1
    save(out/'data.yaml',dict(path=str(out.resolve()),train='images/train',val='images/val',names={i:f'dots_{i+1:02d}' for i in range(63)}))
    save(out/'tile_audit.json',dict(counts=counts,inputs=inputs,training_class_counts=classes,absent_training_classes=[k for k in range(1,64) if not classes[k]]))
    return out/'data.yaml'

def train(data,run,epochs=60,batch=8,seed=SEED):
    import torch,ultralytics
    from ultralytics import YOLO
    if not torch.cuda.is_available():raise RuntimeError('Entrenamiento requiere GPU; evaluación admite CPU.')
    run=Path(run);run.mkdir(parents=True,exist_ok=True);best=run/'weights/best.pt';last=run/'weights/last.pt';done=run/'complete.json'
    config=dict(epochs=epochs,batch=batch,seed=seed,initial='yolov8n.pt',data_sha=sha(data),audit_sha=sha(Path(data).parent/'tile_audit.json'),version=ultralytics.__version__,code=sha(__file__))
    cfg=run/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:raise RuntimeError('Configuración distinta: usa nueva carpeta de corrida.')
    save(cfg,config)
    if done.exists() and best.exists():
        assert json.loads(done.read_text())['weights_sha256']==sha(best)
        return best
    if last.exists():YOLO(str(last)).train(resume=True,device=0)
    else:YOLO('yolov8n.pt').train(data=str(data),epochs=epochs,batch=batch,seed=seed,deterministic=True,device=0,imgsz=IMGSZ,project=str(run.parent),name=run.name,exist_ok=True,workers=2,patience=10,optimizer='AdamW',lr0=.001,cos_lr=True,fliplr=0,flipud=0,mosaic=0,mixup=0,degrees=4,translate=.03,scale=.15,perspective=.0003,hsv_h=0,hsv_s=.10,hsv_v=.25,max_det=2000,save_period=-1,plots=True)
    assert best.exists();save(done,dict(weights_sha256=sha(best)));return best

def fuse(cells,threshold=.35):
    if not cells:return []
    a=np.array([[c.x1,c.y1,c.x2,c.y2] for c in cells]);area=np.prod(a[:,2:]-a[:,:2],axis=1);order=np.argsort([-c.confidence for c in cells],kind='stable');keep=[]
    while len(order):
        i=order[0];keep.append(cells[i]);r=order[1:];inter=np.prod(np.maximum(0,np.minimum(a[i,2:],a[r,2:])-np.maximum(a[i,:2],a[r,:2])),axis=1);iou=inter/np.maximum(area[i]+area[r]-inter,1e-9);order=r[iou<threshold]
    return keep

def predict(model,im,width=WIDTH,tile=TILE,conf=CONF):
    import torch
    src=resize(im,width);w,h=src.size;ar=np.asarray(src);patches=[];offset=[];cells=[]
    for y0,y1 in tile_ranges(h,tile,OVERLAP):
        for x0,x1 in tile_ranges(w,tile,OVERLAP):
            patch=np.full((tile,tile,3),230,np.uint8);patch[:y1-y0,:x1-x0]=ar[y0:y1,x0:x1,::-1];patches.append(patch);offset.append((x0,y0,x1,y1))
    for k in range(0,len(patches),4):
        results=model.predict(patches[k:k+4],imgsz=IMGSZ,conf=conf,iou=.55,agnostic_nms=True,max_det=2000,verbose=False,device=0 if torch.cuda.is_available() else 'cpu')
        for res,(x0,y0,x1,y1) in zip(results,offset[k:k+4]):
            for a,b,c,d,p,cl in res.boxes.data.detach().cpu().numpy()[:,:6]:
                a,b,c,d=max(x0,a+x0),max(y0,b+y0),min(x1,c+x0),min(y1,d+y0)
                if c<=a or d<=b:continue
                if (x0>0 and a-x0<2) or (y0>0 and b-y0<2) or (x1<w and x1-c<2) or (y1<h and y1-d<2):continue
                cells.append(Cell(float(a*im.width/w),float(b*im.height/h),float(c*im.width/w),float(d*im.height/h),int(cl)+1,float(p)))
    return fuse(cells),len(patches)

def seq(cells):return ''.join(chr(0x2800+c.pattern) for row in rows_from_cells(cells) for c in row)
def edit(a,b):
    r=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        n=[i]
        for j,y in enumerate(b,1):n.append(min(n[-1]+1,r[j]+1,r[j-1]+(x!=y)))
        r=n
    return r[-1]
def score(gt,pred):
    pairs=[]
    if gt and pred:
        a=np.array([[x.x1,x.y1,x.x2,x.y2] for x in gt]);b=np.array([[x.x1,x.y1,x.x2,x.y2] for x in pred]);inter=np.prod(np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])),axis=2);iou=inter/np.maximum(np.prod(a[:,2:]-a[:,:2],axis=1)[:,None]+np.prod(b[:,2:]-b[:,:2],axis=1)[None,:]-inter,1e-9);r,c=linear_sum_assignment(np.where(iou>=.5,max(len(a),len(b))+1+iou,0),maximize=True);pairs=[(i,j) for i,j in zip(r,c) if iou[i,j]>=.5]
    return dict(gt=len(gt),pred=len(pred),matched=len(pairs),exact=sum(gt[i].pattern==pred[j].pattern for i,j in pairs),edits=edit(seq(gt),seq(pred)),ref_chars=len(gt))

def features(im,cells):
    gray=np.asarray(resize(im,512).convert('L'),dtype=float)/255;conf=np.array([c.confidence for c in cells]);gaps=[];vertical=[]
    for row in rows_from_cells(cells):
        if len(row)>1:
            delta=np.diff([c.cx for c in row]);pitch=max(1,np.median(delta));gaps.extend(delta/pitch);vertical.extend(abs(np.array([c.cy for c in row])-np.median([c.cy for c in row]))/max(1,np.median([c.height for c in row])))
    return [float(1-conf.mean()) if len(conf) else 1.,float(1-np.quantile(conf,.1)) if len(conf) else 1.,float(np.log1p(len(cells))),float(np.mean(np.array(gaps)>1.8)) if gaps else 0.,float(np.mean(vertical)) if vertical else 0.,float(np.mean(np.diff(gray,axis=0)**2)+np.mean(np.diff(gray,axis=1)**2)),float(gray.mean()),float(gray.std()),float(np.mean((gray<.05)|(gray>.95)))]

def dsbi(repo):
    """External recto deskewed images, reference from row/column annotation, no spaces. No box comparison (different box conventions)."""
    repo=Path(repo);out=[];skipped=[]
    for line in (repo/'test.txt').read_text(encoding='utf-8-sig').splitlines():
        rel=Path(line.strip().replace('\\','/'));p=repo/'data'/rel;p=p.with_name(p.stem+'+recto.jpg');ann=p.with_suffix('.txt')
        if not ann.exists():raise FileNotFoundError(ann)
        lines=ann.read_text(encoding='utf-8-sig').splitlines()
        if len(lines)<4:skipped.append(str(rel));continue
        if not p.exists():raise FileNotFoundError(p)
        rows=[]
        for line in lines[3:]:
            if not line.strip():continue
            x=list(map(int,line.split()));assert len(x)==8 and all(k in (0,1) for k in x[2:]);k=sum(b<<i for i,b in enumerate(x[2:]));
            if k:rows.append((x[0],x[1],k))
        assert len({(a,b) for a,b,k in rows})==len(rows)
        if not rows:skipped.append(str(rel));continue
        out.append(dict(name=rel.as_posix(),path=p,group=rel.parts[0],reference=''.join(chr(0x2800+k) for a,b,k in sorted(rows))))
    return out,skipped

def evaluate(model,samples,out,conditions=('original',),tile=TILE,weight_path=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    identity=dict(weight_sha256=sha(weight_path) if weight_path else None,code_sha256=sha(__file__),tile=tile,width=WIDTH,conf=CONF,conditions=list(conditions),pages=[(s['name'],sha(s['path']),hashlib.sha256(json.dumps(s.get('reference',s.get('boxes'))).encode()).hexdigest()) for s in samples]); identity=json.loads(json.dumps(identity)); stamp=out/'identity.json'
    if stamp.exists() and json.loads(stamp.read_text())!=identity:raise RuntimeError('Evaluation cache identity changed; choose new output directory.')
    save(stamp,identity)
    for s in samples:
        for condition in conditions:
            key=hashlib.sha256((s['name']+'|'+condition).encode()).hexdigest();p=out/(key+'.json')
            if p.exists():rows.append(json.loads(p.read_text()));continue
            im=rgb(s['path']);im=im if condition=='original' else im.filter(ImageFilter.GaussianBlur(2.0)) if condition=='blur' else ImageEnhance.Brightness(im).enhance(.55)
            t=time.perf_counter();cells,n=predict(model,im,tile=tile)
            if 'reference' in s:r=dict(edits=edit(s['reference'],seq(cells)),ref_chars=len(s['reference']),pred=len(cells))
            else:r=score([Cell(a*im.width,b*im.height,c*im.width,d*im.height,k) for a,b,c,d,k in s['boxes']],cells)
            r.update(page=s['name'],group=s['group'],condition=condition,features=features(im,cells),seconds=time.perf_counter()-t,tiles=n);save(p,r);rows.append(r);print(s['name'],condition,r['edits'],flush=True)
    save(out/'pages.json',rows);return rows

def summary(rows):
    edits=sum(x['edits'] for x in rows);chars=sum(x['ref_chars'] for x in rows);result=dict(pages=len(rows),edits=edits,ref_chars=chars,cer=edits/chars if chars else None,median_seconds=float(np.median([x['seconds'] for x in rows])) if rows else None)
    if rows and all('exact' in x for x in rows):
        exact=sum(x['exact'] for x in rows);p=exact/max(1,sum(x['pred'] for x in rows));r=exact/max(1,sum(x['gt'] for x in rows));result.update(precision=p,recall=r,f1=2*p*r/max(1e-12,p+r))
    return result

def risk_fit(rows):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    x=np.asarray([r['features'] for r in rows]);y=np.array([r['edits']/max(1,r['ref_chars'])>TAU for r in rows]);assert len(set(y))==2,'Calibration needs both risk classes; do not use test to repair.'
    models={}
    for name,cols in {'confidence':[0,1],'geometry':[2,3,4],'quality':[5,6,7,8],'combined':list(range(9))}.items():
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,random_state=SEED,max_iter=1000));model.fit(x[:,cols],y);models[name]=(cols,model)
    return models

def risk_report(models,rows):
    from sklearn.metrics import brier_score_loss,roc_auc_score
    x=np.asarray([r['features'] for r in rows]);err=np.array([r['edits']/max(1,r['ref_chars']) for r in rows]);bad=err>TAU;out={}
    for name,(cols,m) in models.items():
        p=m.predict_proba(x[:,cols])[:,1];idx=np.argsort(p,kind='stable');risk=np.cumsum(err[idx])/np.arange(1,len(err)+1);out[name]=dict(brier=float(brier_score_loss(bad,p)),auroc=float(roc_auc_score(bad,p)) if len(set(bad))==2 else None,aurc=float(risk.mean()),curve=[dict(coverage=float((i+1)/len(err)),mean_page_cer=float(risk[i])) for i in range(len(err))],per_page=[dict(page=r['page'],condition=r['condition'],probability=float(q),cer=float(e)) for r,q,e in zip(rows,p,err)])
    return out

def paired_bootstrap(a,b,n=2000):
    # paired at group level; few groups = exploratory only
    A={(r['page'],r['condition']):r for r in a};B={(r['page'],r['condition']):r for r in b};assert A.keys()==B.keys();g=defaultdict(list)
    for k in A:g[A[k]['group']].append(k)
    keys=list(g);rng=np.random.default_rng(SEED);ds=[]
    if len(keys)<2:return dict(groups=len(keys),delta=summary(b)['cer']-summary(a)['cer'],ci95=None,note='No group-level interval: fewer than two identifiable groups.')
    for _ in range(n):
        k=[i for j in rng.choice(keys,len(keys),replace=True) for i in g[j]];den=sum(A[i]['ref_chars'] for i in k);ds.append((sum(B[i]['edits']-A[i]['edits'] for i in k))/max(1,den))
    return dict(groups=len(keys),delta=summary(b)['cer']-summary(a)['cer'],ci95=[float(x) for x in np.quantile(ds,[.025,.975])],note='Exploratory if few or proxy groups; negative favors B.')
