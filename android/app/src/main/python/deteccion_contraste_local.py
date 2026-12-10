"""Vista de contraste local para recuperar relieve débil y escalas pequeñas."""
import cv2
import numpy as np

from fusion_celdas import cell_array


def local_view(detector,pixels,native,former):
    raster=pixels if native is None else native
    h,w=raster.shape
    fx,fy=w/pixels.shape[1],h/pixels.shape[0]
    cells=cell_array(former)
    if len(cells)<12:
        return np.empty((0,68),np.float32)
    width=float(np.median(cells[:,2]-cells[:,0]))*fx
    feature=float(np.clip(width,6.,85.))
    gray=raster.astype(np.float32)
    field=cv2.GaussianBlur(gray,(0,0),max(3.,feature*.83))
    detail=gray-field
    strength=cv2.GaussianBlur(abs(detail),(0,0),max(5.,feature*1.7))
    normalized=np.clip(158.+9.5*detail/np.maximum(2.7,strength),0.,255.).astype(np.uint8)
    # Relaciona el tamaño del mosaico con el ancho observado de una celda.
    working=int(np.clip(27.*w/feature,1152,2240))
    boxes=detector.cells(normalized,width=working)
    boxes[:,:4]/=[fx,fy,fx,fy]
    return boxes
