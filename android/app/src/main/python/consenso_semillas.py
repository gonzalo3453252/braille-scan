"""Recupera una celda cuando las detecciones independientes y el recorte concuerdan."""
import numpy as np
from scipy.spatial import cKDTree

from fusion_celdas import BITS,cell_array,geometry
from lector_fotos import flat_rows
from lector_meta5 import result
from red_zoom import quads
from releer_recortes import zoomed
from zoom_fotos import zoom_image


def candidate_consensus(reading,images,pixels,models,v5):
    original=cell_array(reading)
    if len(original)<8:
        return None
    sources=[cell_array(r) for r in images]
    tags=np.repeat(np.arange(len(sources)),[len(v) for v in sources])
    boxes=np.concatenate(sources)
    if not len(boxes):
        return None
    iou,displacement=geometry(boxes,original)
    distant=~((iou>=.20)&(displacement<=.57)).any(axis=1)
    boxes,tags=boxes[distant],tags[distant]
    if not len(boxes):
        return None
    centers=(boxes[:,:2]+boxes[:,2:4])*.5
    size=np.maximum(3.,np.median(original[:,2:4]-original[:,:2],axis=0))
    tree=cKDTree(centers/size)
    grouped=tree.query_ball_point(centers/size,r=.50)
    used=np.zeros(len(boxes),dtype=bool)
    selected=[]
    count=[]
    pattern_votes=[]
    for i in np.argsort(-boxes[:,4],kind='stable'):
        if used[i]:
            continue
        possible=np.asarray(grouped[i],dtype=int)
        eligible=possible[~used[possible]]
        used[eligible]=True
        ids=[]
        for label in np.unique(tags[eligible]):
            peers=eligible[tags[eligible]==label]
            ids.append(peers[np.argmax(boxes[peers,4])])
        distinct=boxes[ids]
        selected.append(np.average(distinct[:,:4],axis=0,weights=distinct[:,4]+.01))
        count.append(len(ids))
        votes=np.bincount(distinct[:,5].astype(int),minlength=64)
        pattern_votes.append(votes)
    selected=np.asarray(selected,dtype=np.float32)
    votes=np.asarray(pattern_votes)
    count=np.asarray(count)
    iou,near=geometry(selected,v5)
    v5_positions=(iou>=.27)&(near<=.50)&(v5[None,:,4]>=.16)
    use=(count>=2)|v5_positions.any(axis=1)
    if not use.any():
        return None
    selected,votes,count,v5_positions=selected[use],votes[use],count[use],v5_positions[use]
    recognized=zoomed(models,zoom_image(pixels),quads(selected),False)['conjunto']
    pattern=np.argmax(recognized[:,1:],axis=1)+1
    conf=recognized[np.arange(len(pattern)),pattern]
    agreeing=votes[np.arange(len(pattern)),pattern]
    from_v5=(v5_positions&(v5[:,5:].argmax(axis=1)[None,:]+1==pattern[:,None])).any(axis=1)
    stable=(selected[:,2:4]-selected[:,:2])/size
    centres=(selected[:,:2]+selected[:,2:4])*.5
    anchors=(original[:,:2]+original[:,2:4])*.5
    _,nearest=cKDTree(anchors/size).query(centres/size,k=min(15,len(anchors)))
    x,y=(np.abs(anchors[nearest]-centres[:,None])/size).transpose(2,0,1)
    support=((x>=.79)&(x<=3.33)&(y<=.29+.13*x)).sum(axis=1)
    return selected,pattern,conf,agreeing,from_v5,support,np.all((stable>.60)&(stable<1.56),axis=1)


def add_consensus(previous,observations,policy,tolerance):
    if observations is None:
        return previous
    boxes,patterns,strength,votes,v5,curve,sized=observations
    passes=sized&(curve>=policy['vecinas'])
    passes &= ((votes>=2)&(strength>=policy['dos_semillas']))|((votes>=1)&v5&(strength>=policy['con_v5']))
    if not passes.any():
        return previous
    base=cell_array(previous)
    cells=np.concatenate((base,np.c_[boxes[passes],strength[passes],patterns[passes]]))
    bits=np.where((cells[:,5,None].astype(int)&BITS)>0,1.,-1.)
    return previous|result(flat_rows(np.c_[cells[:,:5],bits],tolerance),previous['zoom'])|{
        'recuperadas_por_semillas':int(passes.sum())}
