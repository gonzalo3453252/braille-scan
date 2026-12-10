"""Identifica reflejos y relieves del reverso sin quitar celdas recién recuperadas."""
import numpy as np

from fusion_celdas import cell_array,probabilities
from lector_meta5 import result
from polaridad import optics
from relectura_estructurada import ribbons


def features(pixels,baseline,frame):
    if frame is None:
        return None
    _,_,_,basic,protected,masks=frame
    cells=cell_array(baseline)
    centers,sizes=ribbons(cells)
    scale=np.median(sizes,axis=0)
    rows=[[c for c in row if c['patron']] for row in baseline['renglones']]
    rows=[row for row in rows if row]
    lengths=np.array([len(row) for row in rows])
    centers_y=np.array([np.median([.5*(c['caja'][1]+c['caja'][3]) for c in row]) for row in rows])
    rows_y=np.clip(abs(centers[:,1,None]-centers_y)/scale[1],0.,8.)
    index=np.repeat(np.arange(len(rows)),lengths)
    rows_y[np.arange(len(cells)),index]=8.
    other=np.min(rows_y,axis=1)
    ranks=np.concatenate([np.arange(n) for n in lengths])
    border=np.minimum(ranks,lengths[index]-ranks-1)
    marks=optics(pixels,rows)
    polar=np.zeros((len(cells),5))
    if marks is not None:
        d,c,r,_,pos,neg=marks
        polar=np.column_stack((d,c,r,np.full(len(cells),pos),np.full(len(cells),neg)))
    frame=np.column_stack((basic,polar,other,np.log1p(border),np.log1p(lengths[index]),
                           (masks[:,None] & (1<<np.arange(6))>0).sum(axis=1)))
    return frame,protected


def keep(features,probability,rule):
    vectors,protected=features
    return protected|(probability>=rule['retener'])|(vectors[:,4]>=rule['testigos'])


def close_pairs(observation,frame):
    cells=cell_array(observation)
    centers,size=ribbons(cells)
    local,protected=frame[3:5]
    norm=centers/np.median(size,axis=0)
    gap=abs(norm[:,None]-norm)
    left,right=np.where(np.triu((gap[:,:,0]<.75)&(gap[:,:,1]<.63),k=1))
    support=.31*local[:,4]+.19*local[:,5]+.33*local[:,14]+.17*cells[:,4]+1.2*protected
    better=support[left]>=support[right]
    low=np.where(better,right,left); high=np.where(better,left,right)
    return low,high,gap[left,right],support[high]-support[low],protected


def keep_pairs(frame,pairs,rule):
    low,high,gap,advantage,protected=pairs
    result=np.ones(len(protected),dtype=bool)
    good=(gap[:,0]<=rule['horizontal'])&(gap[:,1]<=rule['vertical'])&(advantage>=rule['ventaja'])
    if rule['testigos']<1.01:
        good&=frame[3][low,4]<rule['testigos']
    good&=~protected[low]
    for i in np.flatnonzero(good)[np.argsort(-advantage[good],kind='stable')]:
        if result[high[i]]:
            result[low[i]]=False
    return result


def apply_kept(baseline,keepers):
    if keepers.all():
        return baseline
    keep_it=iter(keepers)
    rows=[[c for c in row if not c['patron'] or next(keep_it)] for row in baseline['renglones']]
    rows=[row for row in rows if any(c['patron'] for c in row)]
    return baseline|result(rows,baseline['zoom'] or 1.)|{'verificacion_reverso':True}


def discard(baseline,features,rule):
    if not rule or features is None:
        return baseline
    return apply_kept(baseline,keep(features,probabilities(features[0],rule['modelo']),rule))
