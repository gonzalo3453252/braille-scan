"""Canales ópticos mantenidos iguales en entrenamiento e inferencia."""
import cv2
import numpy as np

from lector_relieve import relief


def channels(gray):
    floating = gray.astype(np.float32) / 255
    band = floating - cv2.GaussianBlur(floating, (0, 0), 2.6)
    contrast = cv2.GaussianBlur(band * band, (0, 0), 4.3)
    amplitude = np.clip(np.log2((contrast + .000025) / .00045) * .6, -3, 3)
    return np.concatenate([relief(gray), amplitude[None]], axis=0)
