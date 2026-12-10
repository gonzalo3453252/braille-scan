"""Selecciona el lector ajustado cuando la apariencia se acerca a las fotos de papel."""
import cv2
import numpy as np
from scipy.special import expit

from tipo_pagina import descriptors


def route_features(pixels):
    h, w = pixels.shape
    factor = 400./max(h,w)
    raw = cv2.resize(pixels, (max(16, int(w*factor)), max(16, int(h*factor))), interpolation=cv2.INTER_AREA).astype(np.float32)
    brightness = descriptors(pixels)
    shape = [abs(np.log(w/h))]
    center = raw[raw.shape[0]//10:-raw.shape[0]//10, raw.shape[1]//10:-raw.shape[1]//10]
    if not center.size:
        center = raw
    for sigma in (.8, 2.4, 6.0, 18.):
        blurred = cv2.GaussianBlur(center, (0,0), sigma)
        detail = center-blurred
        amplitude = np.quantile(np.abs(detail), (.40,.75,.93,.985))
        shape.extend(np.log1p(amplitude))
        shape.append(float((detail > amplitude[2]).mean()))
    levels = np.quantile(center, (.05,.25,.5,.75,.95))
    shape.extend((levels/255).tolist())
    return np.r_[brightness, shape]


def route_probability(pixels, model):
    x = np.clip((route_features(pixels)-model['centro'])/model['escala'], -7, 7)
    return float(expit(x @ model['coeficientes']+model['sesgo']))
