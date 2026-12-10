"""Contrasta patrones dudosos con la ampliación de su celda."""
import numpy as np

from lector_meta5 import result
from red_zoom import quads
from releer_recortes import zoomed
from zoom_fotos import zoom_image


def zoom_evidence(models,pixels,original):
    cells=[c for row in original['renglones'] for c in row]
    boxes=np.asarray([c['caja'] for c in cells],np.float32).reshape(-1,4)
    if not len(boxes):
        return np.empty((0,64),np.float32)
    return zoomed(models,zoom_image(pixels),quads(boxes),False)['conjunto']


def revise(original,probability,policy):
    cells=[c for row in original['renglones'] for c in row]
    if not cells:
        return original
    biggest=probability[:,1:].argmax(axis=1)+1
    indices=np.arange(len(cells))
    previous=np.array([c['patron'] for c in cells],dtype=int)
    largest=probability[indices,biggest]
    current=probability[indices,previous]
    switched=(previous!=biggest)&(largest>=policy['minimo'])&(current<=policy['maximo_original'])
    switched &= probability[:,0]<=.20
    final=np.where(switched,biggest,previous)
    edited=iter(final.tolist())
    lines=[[c|{'patron':next(edited)} for c in row] for row in original['renglones']]
    return original|result(lines,original['zoom'])|{'patrones_revisados':int(switched.sum())}
