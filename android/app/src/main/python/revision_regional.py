"""Localiza celdas omitidas con nuevas vistas y las confirma en el original."""
import numpy as np
from scipy.spatial import cKDTree

from fusion_celdas import cell_array
from lector_fotos import fuse
from red_zoom import quads
from releer_recortes import zoomed
from relectura_estructurada import alignment,ribbons
from rescate_local import missing_lines,row_slots
from zoom_fotos import zoom_image


def proposals(read,vista,key):
    old=cell_array(read)
    if len(old)<12 or not vista[key]:
        return None
    keys=(key,) if key!='conjunto' else ('conjunto','42','123','2026')
    sets=[]
    sizes=np.median(old[:,2:4]-old[:,:2],axis=0)
    for seed in keys:
        for source in vista[seed]:
            shape=(source[:,2:4]-source[:,:2])/sizes
            plausible=(shape>=.53).all(axis=1)&(shape<=1.85).all(axis=1)&(source[:,5:].max(axis=1)>.1)
            sets.append(source[plausible])
    if not any(len(a) for a in sets):
        return None
    primary=max(sets,key=len)
    compiled=fuse(sets,primary)
    _,already=alignment(compiled,old)
    centers,sides=ribbons(compiled[:,:4])
    old_centers,_=ribbons(old[:,:4])
    distance=cKDTree(old_centers/sizes).query(centers/sizes)[0]
    available=(~already)&(distance>=.46)
    located,space=row_slots(read,compiled[:,:4])
    options={'strength':compiled[:,4],'mean':compiled[:,:4]}
    located,space=missing_lines(read,options,available,located,space)
    use=available&(located>=0)
    if not use.any():
        return None
    view=compiled[use]
    position=located[use]
    factors=space[use]
    nearest=[]
    for region in sets:
        indices,ok=alignment(view,region)
        value=np.zeros((len(view),7),dtype=np.float32)
        value[ok]=region[indices[ok],4:11]
        nearest.append(value)
    signals=np.stack(nearest).reshape(len(keys),len(vista[key]),len(view),7)
    return view,position,factors,signals,distance[use],sides[use]/sizes


def evidence(read,vista,key,pixels,native,models):
    prepared=proposals(read,vista,key)
    if prepared is None:
        return None
    regions,position,factors,arrays,distance,sizes=prepared
    coords=regions[:,:4]
    raster=pixels if native is None else native
    ratio=np.tile(np.asarray(raster.shape[::-1])/pixels.shape[::-1],2)
    probability=zoomed(models,zoom_image(raster),quads((coords*ratio).astype(np.float32)),True)
    avg=probability['conjunto']
    powers=1<<np.arange(6)
    detector=(regions[:,5:]>=0)@powers
    idx=np.arange(len(coords))
    mix=avg[:,1:].copy()
    mix[idx,np.maximum(0,detector-1)]+=.075*(detector>0)
    labels=mix.argmax(axis=1)+1
    estimate=avg[idx,labels]
    congruence=(np.stack([probability[k][:,1:].argmax(axis=1)+1 for k in models])==labels).mean(axis=0)
    raw_masks=(arrays[:,:,:,1:]>=0)@powers
    good=arrays[:,:,:,0]>.30
    agreeing=(good&(raw_masks==labels[None,None,:])).mean(axis=(0,1))
    view_support=good.any(axis=0).mean(axis=0)
    seed_support=good.any(axis=1).mean(axis=0)
    sorted_scores=np.sort(avg[:,1:],axis=1)
    x=np.column_stack((regions[:,4],distance,sizes,factors,position>=len(read['renglones']),
                       arrays[:,:,:,0].max(axis=(0,1)),view_support,seed_support,agreeing,estimate,congruence,
                       avg[:,0],detector==labels,sorted_scores[:,-1]-sorted_scores[:,-2]))
    return {'boxes':coords,'patron':labels,'rasgos':x,'renglon':position,'seguridad':estimate,'orden':factors}
