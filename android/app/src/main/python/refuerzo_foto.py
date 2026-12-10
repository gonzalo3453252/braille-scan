"""Busca celdas con el detector de apoyo alrededor de la escala confirmada."""
import numpy as np

from lector_fotos import SCALES, detect, recover


def reinforced_view(models, image, photo, policy, individual):
    zoom = photo.get('zoom') or .73
    index = min(range(len(SCALES)),key=lambda i:abs(SCALES[i]-zoom))
    start = max(0,min(index-1,len(SCALES)-3))
    scales = SCALES[start:start+3]
    if photo['celdas']<15:
        scales = SCALES[:4]
    views = detect(models,image,individual=individual,scales=scales)
    config = policy | {'umbral':.50,'huecos_umbral':None}
    output = {}
    for source, collected in views.items():
        by_scale = dict(zip(scales,collected,strict=True))
        proposals = [by_scale.get(s,np.empty((0,11),np.float32)) for s in SCALES]
        output[source] = recover(proposals,config)
    return output
