"""Restauración conservadora para el perfil especializado en papel a doble cara."""
import cv2
import numpy as np

from lector_meta5 import recognize
from perfiles_opticos import paper_rectify, source_coordinates
from restauracion import enhance, remove_moire


CORRECTIONS = {'pantalla': ('trama', 'trama_realce'), 'luz_debil': ('exposicion', 'realce'),
               'oblicua': ('enderezar',), 'desenfoque': ('foco', 'foco_local')}


def corrected(pixels, method):
    if method == 'enderezar':
        fix = paper_rectify(pixels)
        return fix if fix is not None else (pixels, None)
    if method in ('trama', 'trama_realce'):
        image, _ = remove_moire(pixels)
        return (enhance(image) if method == 'trama_realce' else image), None
    if method == 'realce':
        return enhance(pixels), None
    if method == 'exposicion':
        q = float(np.quantile(pixels, .72))
        gain = np.clip(157 / max(20., q), 1., 2.0)
        return np.clip(pixels.astype(np.float32) * gain, 0, 255).astype(np.uint8), None
    if method in ('foco', 'foco_local'):
        raw = pixels.astype(np.float32)
        unsharp = np.clip(raw + .95 * (raw - cv2.GaussianBlur(raw, (0, 0), 1.45)), 0, 255).astype(np.uint8)
        return (enhance(unsharp) if method == 'foco_local' else unsharp), None
    return pixels, None


def read_double(model, pixels, previous, method=None):
    restored, inverse = corrected(pixels, method)
    reading = recognize(model, restored, previous)
    if inverse is not None:
        reading['renglones'] = source_coordinates(reading['renglones'], inverse)
    return reading
