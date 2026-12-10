"""Completa huecos usando retícula, detecciones por franjas y evidencia de relieve."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

from fusion_celdas import BITS,cell_array,probabilities
from lector_fotos import fuse
from lector_meta5 import result
from red_zoom import quads
from releer_recortes import zoomed
from relectura_estructurada import alignment,ribbons
from rescate_local import missing_lines,row_slots
from reticula_zoom import layout
from zoom_fotos import zoom_image


def paper_layout(read):
    return read.get('ruta_seis') in ('rescate_local','geometria_renglones')


def detector_arrays(sets,key):
    names=('conjunto','42','123','2026') if key=='conjunto' else (key,)
    return [*sets[key],*(v for label in names[1:] for v in sets[label])]


def with_bits(cells):
    codes=np.where((cells[:,5,None].astype(int)&BITS)>0,2.,-2.)
    return np.column_stack((cells[:,:5],codes)).astype(np.float32)


def relief_signals(image,anchors,boxes,patterns):
    original=anchors[:,5].astype(int)
    all_boxes=np.concatenate((anchors[:,:4],boxes))
    center,size=ribbons(all_boxes)
    offsets=np.array([[-.25,-.31],[-.25,0],[-.25,.31],[.25,-.31],[.25,0],[.25,.31]])
    samples=(center[:,None]+size[:,None]*offsets).astype(np.float32)
    radius=float(np.clip(np.median(size[:,0])*.105,.8,3.1))
    source=image.astype(np.float32)
    band=cv2.GaussianBlur(source,(0,0),radius)-cv2.GaussianBlur(source,(0,0),3.1*radius)
    gradient=[]
    for dx,dy in ((1,0),(0,1)):
        derivative=cv2.Sobel(band,cv2.CV_32F,dx,dy,ksize=3)
        gradient.append(cv2.remap(derivative,samples[:,:,0],samples[:,:,1],cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE))
    gradient=np.stack(gradient,axis=-1)
    dots=(np.r_[original,patterns][:,None]&BITS)>0
    vectors=(gradient*dots[:,:,None]).sum(axis=1)
    magnitude=np.linalg.norm(gradient,axis=2)
    mass=(magnitude*dots).sum(axis=1)
    coherency=np.linalg.norm(vectors,axis=1)/np.maximum(mass,.02)
    load=mass/np.maximum(1,dots.sum(axis=1))
    answer=len(anchors)
    theta=np.linspace(-np.pi,np.pi,45,endpoint=False)
    axis=np.c_[np.cos(theta),np.sin(theta)]
    unit=vectors/np.maximum(.02,np.linalg.norm(vectors,axis=1,keepdims=True))
    scale=max(.24,np.quantile(load[:answer],.70))
    weights=anchors[:,4]**1.65*np.clip(load[:answer]/scale,0,1.5)*coherency[:answer]
    values=unit@axis.T
    best=(np.maximum(0.,values[:answer]-.58)*weights[:,None]).sum(axis=0).argmax()
    face=values[:,best]
    signed=face*coherency
    support=magnitude@np.ones(6)/6.
    front=float(weights[face[:answer]>=.62].sum()/max(.01,weights.sum()))
    return np.c_[signed[answer:],coherency[answer:],np.log1p(load[answer:]/scale),
                 np.log1p(support[answer:]/scale),np.full(len(boxes),front)]


def candidates(read,shape,groups):
    old=cell_array(read)
    if len(old)<10:
        return None
    _,size=ribbons(old)
    typical=np.median(size,axis=0)
    src=[]
    for group in groups:
        if not len(group):
            src.append(group)
            continue
        _,sides=ribbons(group)
        square=((sides/typical>=.44)&(sides/typical<=1.94)).all(axis=1)
        src.append(group[square&(group[:,4]>=.20)&(group[:,5:].max(axis=1)>=.12)])
    lines=[[cell for cell in line if cell['patron']] for line in read['renglones']]
    lines=[line for line in lines if line]
    meta,coords=layout(lines,shape,True)
    holes=np.asarray([kind in ('hueco','borde') for row in meta for _,kind in row],bool)
    geometry=np.asarray([1. if kind=='hueco' else .63 for row in meta for _,kind in row])[holes]
    potential=coords[holes]
    grid=np.c_[potential.min(axis=1),potential.max(axis=1)]
    options=np.c_[grid,geometry*.30,np.ones((len(grid),6))].astype(np.float32)
    verify=src+[options]
    scattered=[group[~alignment(group,old)[1]] for group in verify]
    if not any(len(x) for x in scattered):
        return None
    joined=fuse(scattered,max(scattered,key=len))
    centers,sizes=ribbons(joined)
    origins,_=ribbons(old)
    distance=cKDTree(origins/typical).query(centers/typical)[0]
    free=(distance>.47)&~alignment(joined,old)[1]
    if not free.any():
        return None
    joined,centers,sizes,distance=joined[free],centers[free],sizes[free],distance[free]
    row,order=row_slots(read,joined[:,:4])
    detected=np.zeros(len(joined)); claims=[]
    for group in src:
        index,ok=alignment(joined,group)
        witnessed=np.zeros((len(joined),7)); witnessed[ok]=group[index[ok],4:]
        claims.append(witnessed)
        detected=np.maximum(detected,witnessed[:,0])
    row,order=missing_lines(read,{'strength':detected,'mean':joined[:,:4]},row<0,row,order)
    grid_index,grid_hit=alignment(joined,options)
    regularity=np.zeros(len(row)); regularity[grid_hit]=geometry[grid_index[grid_hit]]
    use=(row>=0)&((row<len(read['renglones']))|(detected>=.32))
    if not use.any():
        return None
    boxes=joined[use,:4].copy(); cuts=quads(boxes)
    projected=np.flatnonzero(grid_hit[use]&(detected[use]<.43))
    if len(projected):
        cuts[projected]=potential[grid_index[use][projected]]
        boxes[projected]=grid[grid_index[use][projected]]
    return boxes,cuts,row[use],order[use],np.stack(claims)[:,use],regularity[use],distance[use],sizes[use]/typical


def evidence(read,image,native,groups,models):
    proposal=candidates(read,image.shape,groups)
    if proposal is None:
        return None
    boxes,quads_,rows,order,views,grid,distance,size=proposal
    raster=image if native is None else native
    ratio=np.asarray(raster.shape[::-1])/image.shape[::-1]
    estimate=zoomed(models,zoom_image(raster),(quads_*ratio).astype(np.float32),True)
    pooled=estimate['conjunto']
    individual=np.stack([estimate[s] for s in models])
    weights=np.clip(views[:,:,0],0.,1.)
    observed_masks=(views[:,:,1:]>=0)@BITS
    codes=np.arange(64)
    consensus=((observed_masks[:,:,None]==codes[None,None,:])*weights[:,:,None]).sum(axis=0)/max(1,weights.shape[0])
    combined=pooled+.39*consensus
    mask=combined[:,1:].argmax(axis=1)+1
    idx=np.arange(len(mask))
    p=pooled[idx,mask]
    visual=relief_signals(image,cell_array(read),boxes,mask)
    local_counts=np.bincount(rows,minlength=rows.max()+1)[rows]
    features=np.c_[weights.max(axis=0),weights.mean(axis=0),(weights>.33).sum(axis=0),
                   consensus[idx,mask],p,pooled[:,0],combined[idx,mask]-pooled[:,0],
                   np.mean(individual[:,:,1:].argmax(axis=2)+1==mask[None,:],axis=0),
                   order,grid,distance,size,rows>=len(read['renglones']),np.log1p(local_counts),visual]
    return {'cajas':boxes,'patrones':mask,'renglones':rows,'rasgos':features,'confianza':p,
            'mascara_vista':consensus[idx,mask], 'tipo':rows>=len(read['renglones'])}


def review(read,frame,policy,estimates=None):
    if frame is None or not policy:
        return read
    chances=probabilities(frame['rasgos'],policy['modelo']) if estimates is None else estimates
    cutoffs=np.where(frame['tipo'],policy['fila'],policy['umbral'])
    pitch=float(np.median(cell_array(read)[:,2]-cell_array(read)[:,0]))
    if policy.get('apoyo_vecinos'):
        x=frame['cajas'][:,[0,2]].mean(axis=1)/pitch
        for row in np.unique(frame['renglones']):
            members=np.flatnonzero(frame['renglones']==row)
            strong=members[(chances[members]>=cutoffs[members]+.06)&(frame['confianza'][members]>=policy['patron'])]
            if len(strong)<2:
                continue
            distance=abs(x[members,None]-x[strong])
            adjacent=((distance>=.64)&(distance<=3.05)).sum(axis=1)>=2
            cutoffs[members[adjacent]]=np.maximum(.08,cutoffs[members[adjacent]]-policy['apoyo_vecinos'])
    accept=(chances>=cutoffs)&(frame['confianza']>=policy['patron'])
    if policy.get('con_testigo'):
        accept&=(frame['mascara_vista']>.06)|(frame['confianza']>.89)
    if 'frente' in policy:
        signal=frame['rasgos']
        accept&=(signal[:,-1]<.48)|(signal[:,-5]>=policy['frente'])
    if 'respaldo' in policy:
        signal=frame['rasgos']
        accept&=(signal[:,1]>=policy['respaldo'])|(frame['confianza']>=.93)
    if 'piso_fila' in policy:
        accept&=(~frame['tipo'])|(frame['confianza']>=policy['piso_fila'])
    if policy.get('solo_huecos'):
        accept&=~frame['tipo']
    if policy.get('casilla_interior'):
        accept&=(frame['rasgos'][:,12]>.98)&~frame['tipo']
    if policy.get('voto_unanime'):
        accept&=frame['rasgos'][:,7]>.98
    if not accept.any():
        return read
    rows=[list(line) for line in read['renglones']]
    more={}; added=0
    boxes=frame['cajas']; centers,_=ribbons(boxes)
    occupied={}
    for i in np.flatnonzero(accept)[np.argsort(-chances[accept],kind='stable')]:
        row=int(frame['renglones'][i]); x=float(centers[i,0]); positions=occupied.setdefault(row,[])
        if any(abs(x-other)<.64*pitch for other in positions):
            continue
        positions.append(x)
        cell={'caja':boxes[i].tolist(),'patron':int(frame['patrones'][i]),'confianza':float(chances[i])}
        if row<len(rows):
            initial=rows[row]
            index=next((j for j,c in enumerate(initial) if (c['caja'][0]+c['caja'][2])*.5>x),len(initial))
            initial.insert(index,cell)
            added+=1
        else:
            more.setdefault(row,[]).append(cell)
    for line in more.values():
        if len(line)<policy['minimo_fila']:
            continue
        line.sort(key=lambda c:c['caja'][0]+c['caja'][2])
        y=np.median([c['caja'][1]+c['caja'][3] for c in line])
        pos=next((j for j,row in enumerate(rows) if np.median([c['caja'][1]+c['caja'][3] for c in row])>y),len(rows))
        rows.insert(pos,line); added+=len(line)
    return (read|result(rows,read['zoom'] or 1.)|{'recuperadas_reticula':added}
            if added>=policy.get('minimo_foto',1) else read)
