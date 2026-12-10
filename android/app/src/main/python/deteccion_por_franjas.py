"""Busca celdas pequeñas en franjas de la foto a resolución nativa."""
import cv2
import numpy as np

from deteccion_regional import local_gain
from fusion_celdas import cell_array
from lector_fotos import KEYS,detect
from relectura_estructurada import ribbons


def views(image,native,anchor,models):
    """Detecta en dos escalas ligadas al tamaño de celda de cada zona."""
    baseline=cell_array(anchor)
    values={key:[] for key in KEYS}
    if len(baseline)<12:
        return values
    position,span=ribbons(baseline)
    h,w=image.shape
    typical=np.median(span,axis=0)
    source=image if native is None else native
    native_ratio=np.asarray(source.shape[::-1])/image.shape[::-1]
    edges=np.linspace(0,h,5,dtype=int)
    for upper,lower in zip(edges[:-1],edges[1:],strict=True):
        local=(position[:,1]>=upper-typical[1])&(position[:,1]<=lower+typical[1])
        width,height=np.median(span[local],axis=0) if local.sum()>=10 else typical
        margin=max(24,round(1.7*height))
        start=max(0,upper-margin); end=min(h,lower+margin)
        nat_start,nat_end=np.rint([start*native_ratio[1],end*native_ratio[1]]).astype(int)
        area=source[nat_start:nat_end,:]
        scales=((18./width,30./height,False),(23./width,34./height,True))
        for scale_x,scale_y,enhance in scales:
            factor=np.clip([scale_x,scale_y],.59,2.15)
            target=np.maximum(12,np.rint(np.array([w,end-start])*factor)).astype(int)
            texture=cv2.resize(area,tuple(target),interpolation=cv2.INTER_AREA if (target<area.shape[::-1]).all() else cv2.INTER_CUBIC)
            if enhance:
                texture=local_gain(texture,width*factor[0])
            ratio=target/np.array([w,(nat_end-nat_start)/native_ratio[1]])
            for key,groups in detect(models,texture,individual=True,scales=(1.,)).items():
                proposals=groups[0]
                proposals[:,:4]/=np.tile(ratio,2)
                proposals[:,[1,3]]+=nat_start/native_ratio[1]
                y=(proposals[:,1]+proposals[:,3])*.5
                inside=(y>=upper)&(y<lower)
                values[key].append(proposals[inside])
    return {key:[np.concatenate(members[::2]),np.concatenate(members[1::2])] for key,members in values.items()}
