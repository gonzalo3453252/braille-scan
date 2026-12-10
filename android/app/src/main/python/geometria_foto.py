"""Separa la página principal y ordena las celdas de izquierda a derecha."""
import cv2
import numpy as np


def page_seams(gray):
    """Find a dark crease separating the large central page from a side page."""
    height, width = gray.shape
    if min(height, width) < 64:
        return []
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), max(1, width * .0025),
                              sigmaY=max(2, height * .014))
    y = np.linspace(.085 * height, .915 * height, 45).astype(int)
    tangent = np.linspace(-.17, .17, 57)[:, None]
    shift = tangent * (y - height / 2)
    edges = []
    for left in (True, False):
        start, end = (.025, .24) if left else (.76, .975)
        x = np.arange(round(start * width), round(end * width), 2)
        positions = np.clip(np.round(x[:, None, None] + shift).astype(int), 0, width - 1)
        distance = max(8, round(.029 * width))
        middle = smooth[y, positions]
        outside = smooth[y, np.clip(positions + distance, 0, width - 1)]
        inside = smooth[y, np.clip(positions - distance, 0, width - 1)]
        valley = np.minimum(outside - middle, inside - middle)
        support = (valley >= 12).mean(axis=-1)
        strength = np.minimum(np.maximum(valley, 0), 55).mean(axis=-1)
        i, j = np.unravel_index(np.argmax(strength * support ** 2), strength.shape)
        if support[i, j] >= .62 and strength[i, j] >= 14:
            edges.append((left, float(x[i]), float(tangent[j, 0])))
    return edges


def order_cells(boxes):
    """Fit local slopes before reading rows on a mildly curved sheet."""
    if not len(boxes):
        return []
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    width, height = np.median(boxes[:, 2:] - boxes[:, :2], axis=0)
    midpoint = np.median(centers, axis=0)
    span = np.maximum(1, np.ptp(centers, axis=0))
    axis = np.argsort(centers[:, 0])
    observations = []
    for i, a in enumerate(axis):
        start = centers[a]
        for b in axis[i + 1:]:
            end = centers[b]
            dx, dy = end - start
            if dx > 3.4 * width:
                break
            if dx > .57 * width and abs(dy) < .36 * height and abs(dy / dx) < .27:
                observations.append([*((end + start) / 2 - midpoint) / span, dy / dx, min(1, width / dx)])
    coeff = np.zeros(3)
    if len(observations) > 10:
        data = np.asarray(observations)
        features = np.c_[np.ones(len(data)), data[:, :2]]
        weights = data[:, 3]
        for _ in range(5):
            root = np.sqrt(weights)
            coeff = np.linalg.lstsq(features * root[:, None], data[:, 2] * root, rcond=None)[0]
            residuals = np.abs(features @ coeff - data[:, 2])
            weights = data[:, 3] * np.minimum(1, .036 / np.maximum(1e-6, residuals))
        if abs(coeff[0]) > .24 or max(abs(coeff[1:])) > .36:
            coeff = np.array([np.median(data[:, 2]), 0, 0])
    dx, dy = (centers - midpoint).T
    levels = (dy - coeff[0] * dx - .5 * coeff[1] * dx * dx / span[0]) / np.clip(1 + coeff[2] * dx / span[1], .7, 1.3)
    lines = []
    for i in np.argsort(levels):
        if not lines or abs(levels[i] - np.median(levels[lines[-1]])) > .57 * height:
            lines.append([])
        lines[-1].append(i)
    merged = []
    for line in lines:
        if merged:
            last = merged[-1]
            x1, x2 = centers[last, 0], centers[line, 0]
            x_gap = max(x1.min() - x2.max(), x2.min() - x1.max())
            y_gap = abs(np.median(levels[last]) - np.median(levels[line]))
            if x_gap > .42 * width and y_gap < .90 * height:
                last.extend(line)
                continue
        merged.append(line)
    return [[int(i) for i in sorted(line, key=lambda at: centers[at, 0])] for line in merged]


def filter_relief(gray, locations, score_floor=.30):
    """Suppress adjacent-page cells and positions unsupported by local relief."""
    locations = np.asarray(locations).reshape(-1, 11)
    bits = (locations[:, 5:] >= 0) @ (1 << np.arange(6))
    active = (locations[:, 4] >= score_floor) & (bits > 0)
    boxes = locations[:, :4]
    width, height = np.median(boxes[active, 2:] - boxes[active, :2], axis=0) if active.any() else (0, 0)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    x, y = centers.T
    for is_left, mid_x, slope in page_seams(gray):
        seam = mid_x + slope * (y - gray.shape[0] / 2)
        active &= x > seam if is_left else x < seam
    boxes, scores, bits, centers = boxes[active], locations[active, 4], bits[active], centers[active]
    keep = np.ones(len(boxes), dtype=bool)
    for i in np.argsort(-scores):
        if keep[i]:
            distances = np.abs(centers[i] - centers)
            neighbors = np.flatnonzero((distances[:, 0] < .52 * width) & (distances[:, 1] < .82 * height))
            keep[neighbors[scores[neighbors] < scores[i]]] = False
    boxes, scores, bits = boxes[keep], scores[keep], bits[keep]
    groups = order_cells(boxes)
    result = []
    for line in groups:
        if len(line) < 3 and len(groups) >= 6:
            if max(scores[line]) < .56:
                continue
        result.append([{'renglon': len(result) + 1, 'columna': column, 'patron': int(bits[i]),
                        'caja': boxes[i].tolist(), 'confianza': float(scores[i])} for column, i in enumerate(line, 1)])
    return result
