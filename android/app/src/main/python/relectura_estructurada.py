"""Coteja el patrón de cada celda y ordena usando sus posiciones confirmadas."""
import numpy as np
from scipy.spatial import cKDTree

from fusion_celdas import BITS,cell_array,geometry
from lector_fotos import flat_rows
from lector_meta5 import result
from polaridad import optics,screen
from red_zoom import quads
from releer_recortes import zoomed
from zoom_fotos import zoom_image


def ribbons(array):
    centers=(array[:,:2]+array[:,2:4])*.5
    return centers,np.maximum(2.,array[:,2:4]-array[:,:2])


def alignment(boxes,original):
    if not len(original):
        return np.zeros(len(boxes),dtype=int),np.zeros(len(boxes),dtype=bool)
    iou,delta=geometry(boxes,original)
    similarity=iou-.34*delta
    best=similarity.argmax(axis=1)
    index=np.arange(len(boxes))
    return best,(iou[index,best]>=.24)&(delta[index,best]<=.55)


def prepare_photo(pixels,baseline,sources,v5,zoom_models,native=None):
    base=cell_array(baseline)
    candidate=v5[v5[:,4]>=.14]
    if not len(base) and not len(candidate):
        return None
    v5_index,v5_overlap=alignment(candidate,base)
    new=candidate[~v5_overlap]
    boxes=np.concatenate((base[:,:4],new[:,:4]))
    center,size=ribbons(boxes)
    primary=len(base)
    core_centers=center[:primary]
    norm=np.maximum(1.,np.median(size[:primary] if primary else size,axis=0))
    k=min(20,len(boxes))
    neighbor=cKDTree(center/norm).query(center/norm,k=k)[1].reshape(len(boxes),k)
    step=(center[neighbor]-center[:,None])/size[:,None]
    dx,dy=step.transpose(2,0,1)
    row=(abs(dx)>.80)&(abs(dx)<3.35)&(abs(dy)<.25+.125*abs(dx))&(neighbor<primary)
    anchored=np.sum(row,axis=1)
    both=(row&(dx<0)).any(axis=1)&(row&(dx>0)).any(axis=1)
    # Las distribuciones de cada modelo quedan separadas para poder calibrar su peso.
    by_source=[]
    for reading in (baseline,*sources):
        located=cell_array(reading)
        nearest,ok=alignment(boxes,located)
        scores=np.zeros((len(boxes),64),dtype=np.float32)
        if len(located):
            indices=np.flatnonzero(ok)
            scores[indices,located[nearest[indices],5].astype(int)]=np.clip(located[nearest[indices],4],.32,1.)
        by_source.append(scores)
    address,found=alignment(boxes,candidate)
    proposals=np.zeros((len(boxes),64),dtype=np.float32)
    positions=boxes.copy()
    if len(candidate):
        probability=candidate[address[found],5:]
        maximum=np.maximum(.02,probability.max(axis=1,keepdims=True))
        proposals[found,1:]=np.sqrt(probability/maximum)*maximum**.46
        positions[found]=candidate[address[found],:4]
    calibrated=zoomed(zoom_models,zoom_image(pixels),quads(boxes.astype(np.float32)),False)['conjunto']
    native_proposal=calibrated
    if native is not None and max(native.shape)>1.16*max(pixels.shape):
        ratio=np.asarray(native.shape[::-1],dtype=np.float32)/np.asarray(pixels.shape[::-1],dtype=np.float32)
        taller=(boxes*np.tile(ratio,2)).astype(np.float32)
        native_proposal=zoomed(zoom_models,zoom_image(native),quads(taller),False)['conjunto']
    optical_score=np.max(proposals[:,1:],axis=1)
    extra=np.arange(len(boxes))>=primary
    shape=np.maximum(.001,size/norm)
    return {'base':baseline,'boxes':boxes,'v5_boxes':positions,'height':norm[1],'sources':by_source,'v5':proposals,
            'zoom':calibrated,'nativo':native_proposal,'extra':extra,'row_anchors':anchored,'both_sides':both,'v5_confidence':optical_score,
            'width_ratio':shape[:,0],'height_ratio':shape[:,1]}


def crop_scores(stage,policy):
    mixture=policy.get('nativo',0.)
    return (1.-mixture)*stage['zoom']+mixture*stage['nativo']


def classification(stage,policy):
    prior,photo,double,reinforced=stage['sources']
    zoom=crop_scores(stage,policy)
    combined=policy['base']*prior+.48*photo+.34*double+.62*reinforced
    combined+=policy['v5']*stage['v5']+policy['zoom']*np.sqrt(zoom)
    return combined[:,1:].argmax(axis=1)+1


def reconstruction(stage,policy,pixels=None,polar=None):
    if stage is None:
        return result([],1.)
    classes=classification(stage,policy)
    scores=crop_scores(stage,policy)
    extra=stage['extra']
    likely=scores[np.arange(len(classes)),classes]
    width=stage['width_ratio']
    height=stage['height_ratio']
    geometric=(stage['row_anchors']>=2)|(stage['both_sides'])
    matched=scores[:,1:].argmax(axis=1)+1==classes
    allowed=(stage['v5_confidence']>=policy['agregar_v5'])&geometric&matched
    allowed &= (likely>=policy['agregar_zoom'])&(scores[:,0]<=.20)
    allowed &= (width>=.65)&(width<=1.50)&(height>=.65)&(height<=1.50)
    mask=~extra|allowed
    src=stage['boxes']*(1-policy['mover'])+policy['mover']*stage['v5_boxes']
    vals=np.c_[src,np.where(extra,.65,.88),np.where((classes[:,None]&BITS)>0,1.,-1.)][mask]
    if policy['orden']=='previo' and not (extra&allowed).any():
        indices=iter(classes.tolist())
        lines=[[c|{'patron':next(indices)} for c in row if c['patron']] for row in stage['base']['renglones']]
    else:
        lines=flat_rows(vals,policy['tolerancia'])
    if polar:
        lines=screen(lines,optics(pixels,lines),polar)
    return result(lines,stage['base']['zoom'])|{'ruta_seis':'patrones_cotejados','nuevas_confirmadas':int((extra&allowed).sum())}
