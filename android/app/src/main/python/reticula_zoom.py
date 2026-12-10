"""Busca los centros de celdas omitidas dentro de cada renglón observado."""
import numpy as np

from red_zoom import quads


def axes(cells):
    boxes = np.asarray([c['caja'] for c in cells], dtype=np.float32)
    center = .5 * (boxes[:, :2] + boxes[:, 2:])
    spans = boxes[:, 2:] - boxes[:, :2]
    return boxes, center, spans


def direct(line):
    boxes, _, _ = axes(line)
    return quads(boxes), [(c, 'centro') for c in line]


def phase(x, width, belief):
    pitches = width * np.linspace(.90, 1.48, 49)
    shifts = np.linspace(-.49, .49, 37)
    reps = x[:, None, None] / pitches[None, :, None] - shifts
    err = abs(reps - np.rint(reps))
    objective = (np.maximum(0, 1 - err / .28) * belief[:, None, None]).sum(axis=0)
    dx = np.diff(x)
    adjacent_votes = np.maximum(0, 1 - abs(dx[:, None] / pitches - 1.) / .21).sum(axis=0)
    objective += .20 * adjacent_votes[:, None] - .14 * abs(pitches[:, None] / width - 1.15)
    p, t = np.unravel_index(objective.argmax(), objective.shape)
    return np.rint(reps[:, p, t]).astype(int), err[:, p, t], pitches[p]


def row_grid(line, start, limits):
    if len(line) < 5:
        return direct(line)
    boxes, center, size = axes(line)
    width, height = np.median(size, axis=0)
    x = center[:, 0] - np.median(center[:, 0])
    sorted_x = np.argsort(x)
    center, x, size, boxes = center[sorted_x], x[sorted_x], size[sorted_x], boxes[sorted_x]
    ordered = [line[j] for j in sorted_x]
    confidence = np.array([c['confianza'] for c in ordered])
    column, error, step = phase(x, width, confidence)
    faithful = (error < .27) & (size[:, 0] > width * .61) & (size[:, 0] < width * 1.53)
    if (faithful.sum() < max(5, .70 * len(line)) or np.unique(column[faithful]).size < 5 or
            np.ptp(column[faithful]) > 52):
        return direct(line)
    normalized = column / max(4., np.ptp(column[faithful]))
    weights = np.maximum(.2, confidence) * np.maximum(.25, 1 - error / .33)
    degree = 2 if faithful.sum() > 10 else 1
    fit = np.polynomial.polynomial.polyfit(normalized[faithful], center[faithful], degree, w=weights[faithful])
    trend = np.polynomial.polynomial.polyval(normalized, fit).T
    distance = abs(trend - center) / [width, height]
    inlier = faithful & (distance[:, 0] < .38) & (distance[:, 1] < .43)
    if inlier.sum() < 5:
        return direct(line)
    best = {}
    for index in np.flatnonzero(inlier):
        vote = confidence[index] - .45 * distance[index].sum()
        slot = column[index]
        if slot not in best or best[slot][0] < vote:
            best[slot] = (vote, index)
    low, high = min(best), max(best)
    extra_left = int(np.clip(round((center[best[low][1], 0] - start) / step), 1, 4))
    quads_, records = [], []
    for c in range(low - extra_left, high + 4):
        p = c / max(4., np.ptp(column[faithful]))
        expected = np.polynomial.polynomial.polyval(p, fit)
        if np.any(expected < 2) or np.any(expected > np.asarray(limits) - 3):
            continue
        deriv = np.polynomial.polynomial.polyval(p, np.polynomial.polynomial.polyder(fit))
        slope = float(np.clip(deriv[1] / max(1., deriv[0]), -.56, .56))
        span = size[np.argmin(abs(column - c))] * .44 + np.array([width, height]) * .56
        direct_across = np.array([1, slope])
        direct_down = np.array([-.59 * slope, 1])
        corners = np.array([-direct_across - direct_down * span[1] / span[0], direct_across - direct_down * span[1] / span[0],
                            direct_across + direct_down * span[1] / span[0], -direct_across + direct_down * span[1] / span[0]])
        origin = None
        kind = 'borde' if c < low or c > high else 'hueco'
        if c in best:
            index = best[c][1]
            origin = ordered[index]
            expected = .63 * expected + .37 * center[index]
            kind = 'centro'
        records.append((origin, kind))
        quads_.append(expected + .5 * span[0] * corners)
    return np.asarray(quads_, dtype=np.float32).reshape(-1, 4, 2), records


def layout(lines, shape, grid):
    if not lines:
        return [], np.empty((0, 4, 2), np.float32)
    heads = [min(c['caja'][0] for c in row) for row in lines if len(row) >= 5]
    start = float(np.quantile(heads, .27)) if heads else 0.
    choices = [row_grid(row, start, shape[::-1]) if grid else direct(row) for row in lines]
    return [meta for _, meta in choices], np.concatenate([boxes for boxes, _ in choices], axis=0)
