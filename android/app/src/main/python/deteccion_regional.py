"""Genera detecciones nuevas mediante reescalado anisotrópico y relieve local."""
import cv2
import numpy as np

from fusion_celdas import cell_array
from lector_fotos import KEYS,detect


def local_gain(gray,width):
    source=gray.astype(np.float32)
    smooth=cv2.GaussianBlur(source,(0,0),max(4.,float(width)))
    relief=source-smooth
    noise=cv2.GaussianBlur(abs(relief),(0,0),max(7.,float(width*1.8)))
    normalized=np.clip(154.+17.*relief/np.maximum(3.2,noise),0.,255.).astype(np.uint8)
    return normalized


def regional_views(pixels,anchor,models):
    cells=cell_array(anchor)
    if len(cells)<12:
        return {key:[] for key in KEYS}
    width,height=np.median(cells[:,2:4]-cells[:,:2],axis=0)
    delta_x=float(np.clip(15.5/width,.76,1.36))
    delta_y=float(np.clip(24./height,.64,1.29))
    reshaped=cv2.resize(pixels,None,fx=delta_x,fy=delta_y,interpolation=cv2.INTER_CUBIC)
    scale=np.asarray(reshaped.shape[::-1])/pixels.shape[::-1]
    boosted=local_gain(reshaped,width*scale[0])
    modes=((reshaped,False), (boosted[:,::-1].copy(),True), (255-boosted,False))
    by_seed={key:[] for key in KEYS}
    for transformed,flipped in modes:
        for key,view in detect(models,transformed,individual=True,scales=(1.,)).items():
            proposals=view[0]
            if flipped:
                proposals[:,(0,2)]=transformed.shape[1]-1-proposals[:,(2,0)]
                proposals[:,5:]=proposals[:,(8,9,10,5,6,7)]
            proposals[:,:4]/=np.tile(scale,2)
            by_seed[key].append(proposals)
    return by_seed
