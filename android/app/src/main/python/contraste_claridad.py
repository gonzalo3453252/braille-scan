"""Restauración local de la señal y medición de exposición."""
import cv2
import numpy as np
from PIL import Image

from optica import limpiar_trama_local
from restauracion import remove_moire


def weak_light(gray):
    values = gray.astype(np.float32)
    smooth = cv2.GaussianBlur(values, (0, 0), .70)
    ambient = cv2.GaussianBlur(smooth, (0, 0), 7.4)
    signal = smooth - ambient
    noise = values - smooth
    signal_energy = cv2.GaussianBlur(signal * signal, (0, 0), 5.0)
    noise_energy = cv2.GaussianBlur(noise * noise, (0, 0), 5.0)
    snr = signal_energy / (1.6 + noise_energy)
    filtered = signal * np.clip((snr + .50) / (snr + 1.1), .48, 1.)
    multiplier = np.clip(10.5 / np.sqrt(1.45 + signal_energy), .84, 5.4)
    return np.clip(.27 * ambient + 115 + multiplier * filtered, 0, 255).astype(np.uint8)


def local_screen(pixels):
    filtered, global_strength = remove_moire(pixels)
    local, local_strength = limpiar_trama_local(Image.fromarray(filtered))
    return np.asarray(local), global_strength, local_strength


def scene_metrics(pixels, cleaned, periodic):
    raw = cleaned.astype(np.float32)
    smooth = cv2.GaussianBlur(raw, (0, 0), 2.6)
    tone = float(np.quantile(pixels, .67))
    contrast = float(np.quantile(np.abs(raw - smooth), .87))
    return tone, contrast, float(periodic)
