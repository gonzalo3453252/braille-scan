"""Atenúa patrones periódicos y compensa el contraste del relieve."""
import cv2
import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, maximum_filter


def remove_moire(gray):
    source = np.asarray(gray, dtype=np.float32)
    h, w = source.shape
    if min(h, w) < 64:
        return gray, 0.
    # Peak detection uses an apodized high pass; removal uses the unwindowed image.
    detail = source - cv2.GaussianBlur(source, (0, 0), 3.3)
    hann = np.hanning(h).astype(np.float32)[:, None] * np.hanning(w).astype(np.float32)[None]
    spectrum = fft.fftshift(fft.fft2(detail * hann))
    amplitude = np.abs(spectrum)
    logged = np.log1p(amplitude)
    prominence = logged - gaussian_filter(logged, 8.)
    y, x = np.ogrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    radius = (y / h) ** 2 + (x / w) ** 2
    band = (.078 ** 2 < radius) & (radius < .478 ** 2)
    peaks = np.argwhere(band & (prominence > 2.42) & (amplitude == maximum_filter(amplitude, 13)))
    if not len(peaks):
        return gray, 0.
    mask = np.ones_like(source)
    weight = amplitude[tuple(peaks.T)]
    sigma = max(3.5, min(7.5, min(h, w) * .0060))
    reach = round(3 * sigma)
    for cy, cx in peaks[np.argsort(-weight)[:18]]:
        y0, y1 = max(0, cy - reach), min(h, cy + reach + 1)
        x0, x1 = max(0, cx - reach), min(w, cx + reach + 1)
        dy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
        dx = np.arange(x0, x1, dtype=np.float32)[None] - cx
        mask[y0:y1, x0:x1] *= 1 - .992 * np.exp((dx * dx + dy * dy) / (-2 * sigma * sigma))
    correction = fft.ifft2(fft.ifftshift(fft.fftshift(fft.fft2(detail)) * (1 - mask))).real
    rms = float(np.sqrt(np.mean(correction ** 2)))
    if rms < .58:
        return gray, 0.
    fixed = np.clip(source - correction, 0, 255).astype(np.uint8)
    return fixed, rms


def enhance(gray):
    source = gray.astype(np.float32)
    light = cv2.GaussianBlur(source, (0, 0), 9.)
    detail = source - light
    spread = np.sqrt(cv2.GaussianBlur(detail ** 2, (0, 0), 7.0) + 2.25)
    gain = np.clip(9.5 / spread, .92, 3.25)
    means = .69 * light + .31 * 167.
    return np.clip(means + detail * gain, 0, 255).astype(np.uint8)
