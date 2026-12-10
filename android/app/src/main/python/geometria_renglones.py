"""Fusiona propuestas espaciales, confirma celdas y ordena los renglones."""
import numpy as np
from scipy.spatial import cKDTree

from cotejo_multivista import keep_rows
from fusion_celdas import BITS,cell_array,geometry,probabilities
from lector_fotos import flat_rows
from lector_meta5 import result
from polaridad import optics,screen
from relectura_estructurada import alignment,ribbons
from reticula import coordinates,row_groups


def merge_candidates(before,frames,contrast):
    sources=[before[:,:4],*[frame['boxes'] for frame in frames],contrast[:,:4]]
    ranks=[np.full(len(before),1.8)]
    for frame in frames:
        strongest=np.max(frame['optical'][:,:,1:],axis=(0,2))
        body=1-frame['patch'][:,0]
        ranks.append(.23*strongest+.26*body+.25*frame['primary'])
    ranks.append(.68*contrast[:,4])
    boxes=np.concatenate(sources)
    confidence=np.concatenate(ranks)
    center,size=ribbons(boxes)
    unit=np.median(size[:len(before)],axis=0)
    peers=cKDTree(center/unit).query_ball_point(center/unit,1.10)
    free=np.ones(len(boxes),dtype=bool)
    keep=[]
    for i in np.argsort(-confidence,kind='stable'):
        is_previous=i<len(before)
        if not (is_previous or free[i]):
            continue
        found=np.asarray(peers[i],dtype=int)
        candidates=found[np.all(abs(center[found]-center[i])<np.minimum(size[found],size[i])*[.51,.46],axis=1)]
        free[candidates]=False
        keep.append(i)
    return boxes[keep],np.asarray(keep)<len(before)


def view_evidence(boxes,frames,contrast):
    n=len(boxes)
    paths=[]
    for frame in frames:
        indexes,valid=alignment(boxes,frame['boxes'])
        struck=np.flatnonzero(valid)
        linked=indexes[valid]
        shapes=boxes.copy()
        shapes[valid]=frame['positions'][linked]
        votes=np.zeros((n,64),np.float32)
        votes[valid]=frame['patch'][linked]
        present=np.zeros(n)
        present[valid]=frame['primary'][linked]
        neural=np.zeros((n,3),np.float32)
        neural[struck]=frame['neural'][1:,linked,1:].max(axis=2).T
        optical=np.zeros((n,4,64),np.float32)
        optical[struck]=frame['optical'][:,linked,:].transpose(1,0,2)
        paths.append((shapes,present,neural,optical,votes))
    shapes,primary,neural,optical,crops=(np.stack(group) for group in zip(*paths,strict=True))
    loc,valid=alignment(boxes,contrast)
    extra=np.zeros((n,64),np.float32)
    extra_shapes=boxes.copy()
    if valid.any():
        selected=contrast[loc[valid]]
        strength=np.maximum(.025,selected[:,5:].max(axis=1,keepdims=True))
        extra[valid,1:]=np.sqrt(selected[:,5:]/strength)*strength**.48
        extra_shapes[valid]=selected[:,:4]
    return shapes,primary,neural,optical,crops,extra,extra_shapes


def layout_signals(boxes,important,source_confidence):
    center,size=ribbons(boxes)
    native=np.median(size[important],axis=0)
    core=center[important]
    norm=center/native
    peer=cKDTree(core/native).query(norm,k=min(18,len(core)))[1].reshape(len(boxes),-1)
    dx,dy=np.moveaxis((core[peer]-center[:,None])/native,2,0)
    row=(abs(dx)>.73)&(abs(dx)<5.0)&(abs(dy)<.28+.12*abs(dx))
    col=(abs(dy)>1.1)&(abs(dy)<4.9)&(abs(dx)<.45)
    bilateral=(row&(dx<0)).any(axis=1)&(row&(dx>0)).any(axis=1)
    distribution=np.abs(np.log(size/native))
    # Favorece posiciones entre celdas existentes que comparten una línea local.
    dy_fit=np.min(np.where(row,abs(dy),2.5),axis=1)
    page_relative=(norm-np.median(norm[important],axis=0))/np.maximum(3.,np.ptp(norm[important],axis=0))
    rect=np.c_[boxes,np.maximum(.51,source_confidence),np.ones((len(boxes),6))]
    level,w,h,_=coordinates(rect[important])
    strata=row_groups(level,h)
    row_occupancy=np.zeros(len(boxes))
    for section in strata:
        if len(section)<3:
            continue
        point=core[section]
        idx=np.argsort(point[:,0])
        x,y=point[idx].T
        plausible=(center[:,0]>x[0]-2*w)&(center[:,0]<x[-1]+2*w)
        vertical=abs(center[:,1]-np.interp(center[:,0],x,y))/h
        row_occupancy=np.maximum(row_occupancy,plausible*np.maximum(0,1-vertical/.56))
    return native,np.column_stack((row.sum(axis=1),col.sum(axis=1),bilateral,dy_fit,distribution,
                                   row_occupancy,page_relative,abs(page_relative))),size,center


def sequence_votes(boxes,existing,witnesses):
    if not witnesses:
        return np.full(len(boxes),-1.),np.zeros(len(boxes),dtype=int)
    reference_rank=np.full(len(boxes),-1,dtype=int)
    reference_rank[existing]=np.arange(existing.sum())
    votes=np.full((len(witnesses),len(boxes)),np.nan)
    for j,witness in enumerate(witnesses):
        cells=cell_array(witness)
        index,valid=alignment(cells,boxes)
        if not valid.any():
            continue
        visits=index[valid]
        rank=reference_rank[visits]
        anchors=np.flatnonzero(rank>=0)
        for i,k in zip(anchors[:-1],anchors[1:],strict=True):
            r,s=rank[i],rank[k]
            if 1<k-i<=6 and 1<=s-r<=5:
                steps=np.arange(1,k-i)/(k-i)
                ids=visits[i+1:k]
                votes[j,ids]=r+steps*(s-r)
    count=np.isfinite(votes).sum(axis=0)
    centers=np.full(len(boxes),-1.)
    for candidate in np.flatnonzero(count):
        evidence=votes[np.isfinite(votes[:,candidate]),candidate]
        median=np.median(evidence)
        accept=abs(evidence-median)<=1.35
        if accept.any():
            centers[candidate]=np.median(evidence[accept])
            count[candidate]=accept.sum()
    return centers,count


def prepare_layout(baseline,frames,contrast,witnesses=()):
    before=cell_array(baseline)
    frames=[frame for frame in frames if frame is not None]
    if len(before)<12 or not frames:
        return None
    boxes,existing=merge_candidates(before,frames,contrast)
    shapes,primary,neural,signals,crops,extra,extra_shapes=view_evidence(boxes,frames,contrast)
    optical=signals.max(axis=0)
    best=optical[:,:,1:].max(axis=2)
    mass=best.max(axis=1)
    detector=extra[:,1:].max(axis=1)
    crop_mean=crops.sum(axis=0)/np.maximum(1.,(crops.sum(axis=2)>0).sum(axis=0))[:,None]
    weight=primary+.25*signals[:,:,:,1:].max(axis=(2,3))+.20*np.max(neural,axis=2)
    pool=boxes+np.sum(shapes*weight[:,:,None],axis=0)+extra_shapes*detector[:,None]*.5
    mean=pool/(1+weight.sum(axis=0)+.5*detector)[:,None]
    unit,spatial,size,center=layout_signals(boxes,existing,np.maximum(mass,detector))
    pattern_vote=(.48*optical[:,0]+.64*optical[:,1]+.61*optical[:,2]+.23*optical[:,3]+.42*extra)*.82
    pattern_vote+=1.16*np.sqrt(crop_mean)
    labels=pattern_vote[:,1:].argmax(axis=1)+1
    idx=np.arange(len(labels))
    prior_match,ok=alignment(boxes,before)
    labels[existing&ok]=before[prior_match[existing&ok],5].astype(int)
    vote_count=((optical[:,:,1:].argmax(axis=2)+1==labels[:,None])&(best>.36)).sum(axis=1)
    aligned_contrast=(extra[:,1:].argmax(axis=1)+1==labels)&(detector>.35)
    x=np.column_stack((existing,primary.mean(axis=0),primary.max(axis=0),neural.max(axis=0),best,
                       crop_mean[:,0],crop_mean[:,1:].max(axis=1),crop_mean[idx,labels],(best>.37).sum(axis=1),
                       (best>.52).sum(axis=1),vote_count,detector,aligned_contrast,spatial[:,:7]))
    relative=(mean-boxes)/np.tile(size,2)
    coords=np.column_stack((relative,np.log(size/unit),spatial[:,7:],existing,mass,detector,
                            detector[:,None]*((extra_shapes-boxes)/np.tile(size,2)),np.ones(len(boxes))))
    slots,supported=sequence_votes(boxes,existing,witnesses)
    x=np.column_stack((x,supported,np.clip(supported,0,1)))
    return {'boxes':boxes,'mean':mean,'existing':existing,'labels':labels,'presence':x,'coordinates':coords,
            'size':size,'strength':np.maximum(mass,detector),'ranuras':slots,'votos_orden':supported}


def corrected_boxes(frame,model):
    shift=frame['coordinates']@np.asarray(model)
    return frame['boxes']+np.clip(shift,-.36,.36)*np.tile(frame['size'],2)


def insert_ordered(baseline,boxes,patterns,likelihood,slots,mask):
    indices=np.flatnonzero(mask)
    boundaries={}
    for index in indices[np.argsort(slots[indices],kind='stable')]:
        slot=int(np.floor(slots[index]))
        item={'caja':boxes[index].tolist(),'patron':int(patterns[index]),'confianza':float(likelihood[index])}
        boundaries.setdefault(slot,[]).append(item)
    result_rows=[]
    consumed=0
    for line in baseline['renglones']:
        new_line=[]
        for cell in line:
            new_line.append(cell)
            if cell['patron']:
                new_line.extend(boundaries.get(consumed,()))
                consumed+=1
        result_rows.append(new_line)
    return result_rows,len(indices)


def filter_new(lines,pixels,polar,protected):
    filtered=screen(lines,optics(pixels,lines),polar)
    if protected is None:
        return filtered
    survive={tuple(cell['caja']) for row in filtered for cell in row}|protected
    return [kept for row in lines if (kept:=[cell for cell in row if tuple(cell['caja']) in survive])]


def emit(frame,policy,baseline,pixels=None,polar=None):
    if frame is None or not policy:
        return baseline
    predictions=probabilities(frame['presence'],policy['presencia'])
    retained=np.where(frame['existing'],predictions>=policy['retener'],predictions>=policy['recuperar'])
    protect=policy.get('proteger_previas',False)
    if protect:
        retained|=frame['existing']
    coords=corrected_boxes(frame,policy['cajas']) if policy['cajas'] else frame['mean']
    amount=policy['recolocar']
    boxes=(1-amount)*frame['boxes']+amount*coords
    mode=policy.get('mantener_filas')
    original=cell_array(baseline)[:,:4] if mode else boxes[frame['existing']]
    protected={tuple(box) for box in original} if polar and protect else None
    if mode=='consenso':
        passes=(predictions>=policy['recuperar'])&(~frame['existing'])&(frame['votos_orden']>=2)&(frame['ranuras']>=0)
        rows,added=insert_ordered(baseline,boxes,frame['labels'],predictions,frame['ranuras'],passes)
        if polar and added:
            rows=filter_new(rows,pixels,polar,protected)
        return result(rows,baseline['zoom'])|{'ruta_seis':'geometria_renglones','celdas_restituidas':added}
    if mode:
        stage={'primary':frame['existing'],'boxes':frame['boxes'],'positions':boxes}
        rows,added=keep_rows(baseline,stage,frame['labels'],retained&~frame['existing'],predictions)
        if polar and added:
            rows=filter_new(rows,pixels,polar,protected)
        return result(rows,baseline['zoom'])|{'ruta_seis':'geometria_renglones','celdas_restituidas':added}
    bits=np.where((frame['labels'][:,None]&BITS)>0,1.,-1.)
    coded=np.c_[boxes,np.where(frame['existing'],.88,np.maximum(.54,predictions)),bits][retained]
    if not len(coded):
        return baseline
    if policy['nivelar']:
        levels,_,_,_=coordinates(coded)
        mid=coded[:,[1,3]].mean(axis=1)
        move=policy['nivelar']*(levels-(mid-np.median(mid)))
        moved=coded.copy()
        moved[:,[1,3]]+=move[:,None]
        lines=flat_rows(moved,policy['tolerancia'])
        original={tuple(b):a.tolist() for b,a in zip(moved[:,:4],coded[:,:4],strict=True)}
        for row in lines:
            for cell in row:
                cell['caja']=original[tuple(cell['caja'])]
    else:
        lines=flat_rows(coded,policy['tolerancia'])
    if polar:
        lines=filter_new(lines,pixels,polar,protected)
    return result(lines,baseline['zoom'])|{'ruta_seis':'geometria_renglones',
                                           'celdas_restituidas':int((retained&~frame['existing']).sum())}
