"""Revisa celdas y huecos a mayor resolución con el modelo de fotos."""
import cv2
import numpy as np

from lector_meta5 import result
from releer_recortes import reread, zoomed
from reticula_zoom import layout


def zoom_image(gray):
    return np.stack((gray, cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8,8)).apply(gray)), axis=-1)


def candidates(models, pixels, prior, methods):
    result_by_name = {}
    for grid in (False, True):
        chosen = [name for name in methods if (name != 'reclasificar') == grid]
        if not chosen:
            continue
        meta, positions = layout(prior['renglones'], pixels.shape, grid)
        if not len(positions):
            result_by_name.update({key:prior for key in chosen})
            continue
        values = zoomed(models, zoom_image(pixels), positions, False)['conjunto']
        bounds = np.c_[positions.min(axis=1), positions.max(axis=1)]
        for key in chosen:
            lines, confidence = reread(meta, bounds, values, key)
            result_by_name[key] = result(lines, prior['zoom']) | {'confianza_zoom': confidence}
    return result_by_name
