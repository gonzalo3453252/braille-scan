"""Alineación de renglones usando la posición y la confianza de las celdas."""
import numpy as np
from scipy.spatial import cKDTree


def neighbors(points, width, height):
    norm = points / [width, height]
    near = cKDTree(norm).query(norm, k=min(16, len(points)))[1]
    pair = np.broadcast_to(np.arange(len(points))[:, None], near.shape)
    offset = points[near] - points[pair]
    return pair, near, offset


def support(cells):
    weights = np.maximum(cells[:, 4] - .32, 0) * (cells[:, 5:] >= 0).any(axis=1)
    ok = weights > 0
    if ok.sum() < 4:
        return float(weights.sum())
    core = cells[ok]
    width, height = np.median(core[:, 2:4] - core[:, :2], axis=0)
    points = (core[:, :2] + core[:, 2:4]) / 2
    _, _, offsets = neighbors(points, width, height)
    dx, dy = np.abs(offsets).transpose(2, 0, 1)
    on_row = (dx > .92 * width) & (dx < 3.3 * width) & (dy < .28 * height + .15 * dx)
    aligned = np.minimum(2., on_row.sum(axis=1)) / 2
    certainty = np.tanh(np.abs(core[:, 5:]) / 3).mean(axis=1)
    return float(np.sum(weights[ok] * (.49 + .51 * aligned) * (.70 + .30 * certainty)))


def coordinates(cells):
    """Estima pendiente y curvatura dominante a partir de pares cercanos."""
    points = (cells[:, :2] + cells[:, 2:4]) / 2
    width, height = np.median(cells[:, 2:4] - cells[:, :2], axis=0)
    origin = np.median(points, axis=0)
    span = np.maximum([5., 5.], np.ptp(points, axis=0))
    if len(points) < 8:
        return points[:, 1], width, height, None
    pair, near, offset = neighbors(points, width, height)
    dx, dy = offset.transpose(2, 0, 1)
    eligible = (dx > .79 * width) & (dx < 3.25 * width) & (np.abs(dy) < .56 * dx) & (np.abs(dy) < .88 * height)
    left, right = pair[eligible], near[eligible]
    if len(left) < 12:
        return points[:, 1], width, height, None
    weights = (cells[left, 4] * cells[right, 4]) ** 1.5
    gradient = dy[eligible] / dx[eligible]
    half = (points[left] + points[right]) / 2
    features = np.c_[np.ones(len(half)), (half - origin) / span]
    angles = np.linspace(-.54, .54, 107)
    votes = (np.maximum(0, 1 - np.abs(gradient[:, None] - angles) / .084) * weights[:, None]).sum(axis=0)
    center = angles[np.argmax(votes)]
    strength = weights * np.minimum(1., .065 / np.maximum(1e-5, np.abs(gradient - center))) ** 2
    for _ in range(5):
        w = np.sqrt(strength)
        coeff = np.linalg.lstsq(features * w[:, None], gradient * w, rcond=None)[0]
        error = np.abs(features @ coeff - gradient)
        strength = weights * np.minimum(1., .048 / np.maximum(1e-5, error)) ** 2
    if abs(coeff[0]) > .56 or np.max(np.abs(coeff[1:])) > .70:
        coeff = np.array([center, 0., 0.])
    x, y = (points - origin).T
    y = (y - coeff[0] * x - .5 * coeff[1] * x ** 2 / span[0]) / np.clip(1 + coeff[2] * x / span[1], .58, 1.53)
    return y, width, height, (origin, span, coeff)


def phase(values, weights, periods, tolerance):
    shifted = values - np.median(values)
    phases = np.linspace(-.5, .5, 23)
    units = shifted[:, None, None] / periods[None, :, None] - phases[None, None, :]
    errors = np.abs(units - np.rint(units))
    fits = (np.maximum(0, 1 - errors / tolerance) * weights[:, None, None]).sum(axis=0)
    i, j = np.unravel_index(np.argmax(fits), fits.shape)
    return np.rint(units[:, i, j]).astype(int), errors[:, i, j]


def row_groups(level, height):
    groups = []
    centers = []
    for index in np.argsort(level):
        if not groups or abs(level[index] - np.median(centers[-1])) > .57 * height:
            groups.append([])
            centers.append([])
        groups[-1].append(index)
        centers[-1].append(level[index])
    return groups


def row_filter(points, groups, weights, width):
    gaps = [dx for group in groups for dx in np.diff(np.sort(points[group, 0])) if 1.02 * width < dx < 2.30 * width]
    if len(gaps) < 10:
        return groups
    options = np.linspace(1.05 * width, 2.25 * width, 46)
    pitch = options[np.argmax(np.maximum(0, 1 - np.abs(np.array(gaps)[:, None] - options) / (.17 * width)).sum(0))]
    refined = []
    for group in groups:
        if len(group) < 7 or np.ptp(points[group, 0]) < 5 * pitch:
            refined.append(group)
            continue
        ids, error = phase(points[group, 0], weights[group], pitch * np.linspace(.79, 1.23, 31), .27)
        use = error < .26
        if use.mean() < .71 or len(set(ids[use])) < 6:
            refined.append(group)
            continue
        winners = {}
        for j, index in enumerate(group):
            if error[j] >= .36 and weights[index] < .70:
                continue
            quality = error[j] - .34 * weights[index]
            if ids[j] not in winners or quality < winners[ids[j]][0]:
                winners[ids[j]] = (quality, index)
        refined.append([index for _, index in winners.values()])
    return refined


def align(locations, floor, mode):
    bits = (locations[:, 5:] >= 0) @ (1 << np.arange(6))
    use = (locations[:, 4] >= floor) & (bits > 0)
    cells, bits = locations[use], bits[use]
    if not len(cells):
        return [], None
    width, height = np.median(cells[:, 2:4] - cells[:, :2], axis=0)
    xy = (cells[:, :2] + cells[:, 2:4]) / 2
    locations_scaled = xy / [width, height]
    local = cKDTree(locations_scaled).query_ball_point(locations_scaled, .43)
    kept = np.ones(len(cells), dtype=bool)
    for i in np.argsort(-cells[:, 4], kind='stable'):
        if kept[i]:
            kept[local[i]] = False
            kept[i] = True
    cells, bits, xy = cells[kept], bits[kept], xy[kept]
    level, width, height, transform = coordinates(cells)
    score = cells[:, 4]
    groups = row_groups(level, height)
    if mode in ('vertical', 'reticula') and len(cells) >= 36 and np.ptp(level) > 4.2 * height:
        ranks, error = phase(level, score ** 2, height * np.linspace(1.08, 2.32, 58), .26)
        core = error < .26
        if (score[core] ** 2).sum() >= .72 * (score ** 2).sum() and len(set(ranks[core])) >= 4:
            include = core | ((error < .37) & (score >= .77))
            groups = [np.flatnonzero(include & (ranks == rank)).tolist() for rank in sorted(set(ranks[include]))]
    if mode == 'reticula':
        groups = row_filter(xy, groups, score ** 2, width)
    lines = []
    for group in groups:
        if group:
            lines.append([{'patron': int(bits[i]), 'caja': cells[i, :4].tolist(), 'confianza': float(score[i])}
                          for i in sorted(group, key=lambda k: xy[k, 0])])
    return lines, transform
