"""Mide el contraste de los puntos para descartar marcas débiles del papel."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def relief_strength(pixels, lines, feature):
    cells = [c for line in lines for c in line]
    if not cells:
        return np.empty((0, 2)), np.empty(0)
    gray = pixels.astype(np.float32)
    band = cv2.GaussianBlur(gray, (0, 0), .70) - cv2.GaussianBlur(gray, (0, 0), 3.7)
    height, width = pixels.shape
    centers, intensities = [], []
    for cell in cells:
        x0, y0, x1, y1 = cell['caja']
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        centers.append((cx, cy))
        w, h = x1 - x0, y1 - y0
        if feature == 'celda':
            block = band[max(0, int(y0)):min(height, int(y1) + 1), max(0, int(x0)):min(width, int(x1) + 1)]
            intensities.append(np.diff(np.quantile(block, [.05, .95]))[0] if block.size else 0.)
        else:
            spans = []
            for dot in range(6):
                if not cell['patron'] & (1 << dot):
                    continue
                x = cx + (-.25 if dot < 3 else .25) * w
                y = cy + (dot % 3 - 1) * .31 * h
                radius = .25 * w
                block = band[max(0, int(y - radius)):min(height, int(y + radius) + 1),
                             max(0, int(x - radius)):min(width, int(x + radius) + 1)]
                spans.append(np.ptp(block) if block.size else 0.)
            intensities.append(np.median(spans))
    return np.asarray(centers), np.asarray(intensities)


def relative(centers, strength, local):
    if not len(strength):
        return strength
    if local:
        neighbors = cKDTree(centers).query(centers, k=min(30, len(strength)))[1].reshape(len(strength), -1)
        normal = np.quantile(strength[neighbors], .75, axis=1)
    else:
        normal = np.quantile(strength, .72)
    return strength / np.maximum(.01, normal)


def filter_lines(lines, strengths, limit):
    kept = iter(strengths >= limit)
    return [filtered for line in lines if (filtered := [cell for cell in line if next(kept)])]
