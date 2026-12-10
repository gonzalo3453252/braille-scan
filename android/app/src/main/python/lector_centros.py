"""Combina detección densa y lectura por celda, con los filtros del prototipo."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
import tensores_ocr as torch

from lector_claridad import checked, inspect_scene, make_reading
from lector_meta5 import result
from red_zoom import crop, predict_crops
from reticula import align, coordinates, row_groups
from reticula_zoom import phase
from tipo_pagina import probability
from red_centros import features, REG_SCALE, STRIDE


SCALES = (.78, 1., 1.29)
BITS = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(np.float32) * 2 - 1
OPTIONS = {
    'preciso': (.52, .41, .20, 'vertical'),
    'muy_preciso': (.62, .48, .17, 'vertical'),
    'conservador': (.36, .43, .23, 'vertical'),
    'equilibrado': (.29, .34, .28, 'vertical'),
    'amplio': (.22, .30, .36, 'vertical'),
    'reticula': (.24, .32, .32, 'reticula'),
    'filas': (.27, .32, .31, 'filas'),
    'guiado': (.32, .33, .26, 'guiado'),
    'guiado_conservador': (.40, .40, .22, 'guiado'),
}
RECOVERY = {'recupera_preciso': 'preciso', 'recupera_guiado': 'guiado', 'recupera_conservador': 'conservador'}


def peaks(activation, scale, shape):
    raw = activation[0].numpy()
    confidence = 1. / (1. + np.exp(-np.clip(raw, -20, 20)))
    best = cv2.dilate(confidence, np.ones((5, 5), np.uint8))
    yy, xx = np.where((confidence >= best) & (confidence > .175))
    origins = np.c_[xx, yy].astype(np.float32) * STRIDE
    vertices = activation[1:].numpy()[:, yy, xx].T.reshape(-1, 4, 2)
    quads = (origins[:, None] + REG_SCALE * vertices) / scale
    center = quads.mean(axis=1)
    span = np.ptp(quads, axis=1)
    width, height = span.T
    valid = ((width >= 6.) & (height >= 9.) & (width <= 100.) & (height <= 142.) & (width >= .30 * height) &
             (width <= 1.55 * height) & np.all((center >= 1.) & (center < np.asarray(shape[::-1]) - 1), axis=1))
    return quads[valid], confidence[yy, xx][valid]


def merge(candidates):
    vertices = np.concatenate([q for q, _ in candidates])
    weights = np.concatenate([p for _, p in candidates])
    if not len(weights):
        return vertices, weights
    scale_index = np.repeat(np.arange(len(candidates)), [len(p) for _, p in candidates])
    points = vertices.mean(axis=1)
    sizes = np.ptp(vertices, axis=1)
    fixed_scale = np.median(sizes[weights >= .37] if (weights >= .37).any() else sizes, axis=0)
    fixed_scale = np.maximum(fixed_scale, [8., 11.])
    closest = cKDTree(points / fixed_scale).query_ball_point(points / fixed_scale, .48)
    used = np.zeros(len(points), dtype=bool)
    result, strength = [], []
    for i in np.argsort(-weights, kind='stable'):
        if used[i]:
            continue
        around = np.array(closest[i], dtype=int)
        around = around[~used[around]]
        similar = np.all(abs(sizes[around] - sizes[i]) < sizes[i] * .48, axis=1)
        keep = around[similar]
        used[keep] = True
        importance = weights[keep] ** 2
        result.append((vertices[keep] * importance[:, None, None]).sum(axis=0) / importance.sum())
        votes = np.unique(scale_index[keep]).size
        strength.append(min(.995, weights[i] + .056 * (votes - 1)))
    strength = np.asarray(strength, np.float32)
    use = strength >= .22
    return np.asarray(result, np.float32)[use], strength[use]


@torch.inference_mode()
def detections(models, cleaned, individual=False):
    pool = {name: [] for name in models} if individual else {}
    pool['centros'] = []
    for ratio in SCALES:
        sized = cleaned if ratio == 1 else cv2.resize(cleaned, None, fx=ratio, fy=ratio,
                                                     interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC)
        tensor = torch.from_numpy(features(sized)[None]).contiguous(memory_format=torch.channels_last)
        fields = {name: model(tensor)[0].cpu() for name, model in models.items()}
        joint = torch.stack(tuple(fields.values())).mean(dim=0)
        for name, predicted in ((fields if individual else {}) | {'centros': joint}).items():
            pool[name].append(peaks(predicted, ratio, cleaned.shape))
    return {name: merge(values) for name, values in pool.items()}


def magnify(zoom, pixels, clean, vertices):
    if not len(vertices):
        return np.empty((0, 64), dtype=np.float32)
    source = np.stack((pixels, clean), axis=-1)
    delta = (vertices[:, 1:2] - vertices[:, :1]) * .062 + (vertices[:, 3:4] - vertices[:, :1]) * .039
    landscape = np.concatenate((vertices, vertices + delta, vertices - delta), axis=0)
    patches = crop(source, landscape)
    predictions = [predict_crops(net, patches).reshape(3, len(vertices), 64).mean(axis=0) for net in zoom.values()]
    return np.mean(predictions, axis=0)


def analyze(detector, zoom, pixels, individual=False, cleaned=None):
    clean = inspect_scene(pixels)[0] if cleaned is None else cleaned
    batch = detections(detector, clean, individual)
    result = {}
    for name, (vertices, strength) in batch.items():
        probability = magnify(zoom, pixels, clean, vertices)
        boxes = np.c_[vertices.min(axis=1), vertices.max(axis=1)]
        result[name] = (boxes, strength, probability)
    return result, clean


def guided(cells, strength):
    """Ancla filas a los centros más fiables y rechaza picos fuera de la retícula."""
    core = (strength >= .53) & (cells[:, 4] >= .54)
    if core.sum() < 12:
        return align(cells[strength >= .45], .15, 'vertical')[0]
    _, width, height, orientation = coordinates(cells[core])
    xy = .5 * (cells[:, :2] + cells[:, 2:4])
    level = xy[:, 1].copy()
    if orientation is not None:
        origin, span, coeff = orientation
        x, y = (xy - origin).T
        level = (y - coeff[0] * x - .5 * coeff[1] * x ** 2 / span[0]) / np.clip(1 + coeff[2] * x / span[1], .58, 1.53)
    strong_positions = np.flatnonzero(core)
    groups = [strong_positions[r] for r in row_groups(level[core], height) if len(r) >= 3]
    if len(groups) < 2:
        return align(cells[strength >= .45], .15, 'vertical')[0]
    regular = []
    for group in groups:
        sequence = group[np.argsort(xy[group, 0])]
        xx = xy[sequence, 0]
        center = np.median(xx)
        columns, errors, period = phase(xx - center, float(np.median(cells[sequence, 2] - cells[sequence, 0])), cells[sequence, 4])
        fit = errors < .25
        if fit.sum() < max(3, .59 * len(fit)):
            continue
        start = np.median((xx - period * columns)[fit])
        altitude = np.median(level[sequence[fit]])
        row_strength = float(cells[sequence[fit], 4].sum())
        regular.append((altitude, start, period, min(columns[fit]), max(columns[fit]), row_strength))
    if len(regular) < 2:
        return align(cells[strength >= .45], .15, 'vertical')[0]
    typical = np.median([row[-1] for row in regular])
    strongest = [row for row in regular if row[-1] >= max(1.7, .26 * typical)]
    if len(strongest) < 2:
        return align(cells[strength >= .45], .15, 'vertical')[0]
    levels = np.array([row[0] for row in strongest])
    assigned = np.argmin(abs(level[:, None] - levels[None]), axis=1)
    output = []
    for index, (altitude, start, period, left, right, _) in enumerate(strongest):
        candidates = np.flatnonzero((assigned == index) & (abs(level - altitude) < .40 * height))
        cols = (xy[candidates, 0] - start) / period
        slots = np.rint(cols).astype(int)
        distance = abs(cols - slots)
        allowed = (distance < .31) & (slots >= left - 3) & (slots <= right + 3)
        chosen = {}
        for i, slot, residual in zip(candidates[allowed], slots[allowed], distance[allowed], strict=True):
            vote = .56 * strength[i] + .44 * cells[i, 4] - .59 * residual - .36 * abs(level[i] - altitude) / height
            if slot not in chosen or vote > chosen[slot][0]:
                chosen[slot] = (vote, i)
        indices = [chosen[slot][1] for slot in sorted(chosen)]
        if len(indices) < 3:
            continue
        output.append([{'caja': cells[i, :4].tolist(), 'confianza': float(cells[i, 4]),
                        'patron': int((cells[i, 5:] >= 0) @ (1 << np.arange(6)))} for i in indices])
    return output if output else align(cells[strength >= .45], .15, 'vertical')[0]


def decode(encoded, mode):
    boxes, score, posterior = encoded
    if not len(boxes):
        return []
    floor, reading, empty_limit, geometry = OPTIONS[mode]
    patterns = posterior[:, 1:].argmax(axis=1) + 1
    strongest = posterior[np.arange(len(boxes)), patterns]
    blank = posterior[:, 0]
    # A good peak can rescue an ambiguous pattern, while the zoom must reject empty patches.
    good = ((score >= floor) & (blank <= empty_limit) &
            ((strongest >= reading) | ((score >= .66) & (strongest >= .23))))
    combined = np.maximum(.17, np.sqrt(score * np.maximum(.20, strongest)))
    cells = np.c_[boxes[good], combined[good], BITS[patterns[good]]]
    if not len(cells):
        return []
    if geometry == 'guiado':
        return guided(cells, score[good])
    lines, _ = align(cells, .15, geometry)
    if len(lines) >= 4:
        lines = [row for row in lines if len(row) >= 3 or max(c['confianza'] for c in row) >= .64]
    return lines


def verified(engine, image, clean, old, lines, mode):
    if not lines:
        return None
    verifier, filters = engine[1], engine[3]
    reading = result(lines, old['zoom']) | {'ruta_centros': mode}
    measured = make_reading(reading, clean, [verifier])
    measurement = checked(measured, mode, filters['seleccion'])
    if not measurement['celdas']:
        return None
    ink = filters.get('tinta')
    if not old['celdas'] and ink and probability(image, ink) >= ink['umbral']:
        return None
    return measurement


def recover(old, extra, mode):
    """Rellena saltos con evidencia fotográfica, conservando las celdas ya leídas."""
    if not extra or not old['celdas']:
        return None
    supplement = [cell for row in extra['renglones'] for cell in row if cell['confianza'] >= .56]
    if not supplement:
        return None
    corners = np.array([c['caja'] for c in supplement])
    points = .5 * (corners[:, :2] + corners[:, 2:])
    reading = []
    used = set()
    for row in old['renglones']:
        if len(row) < 5:
            reading.append(row)
            continue
        boxes = np.array([c['caja'] for c in row])
        width, height = np.median(boxes[:, 2:] - boxes[:, :2], axis=0)
        xy = .5 * (boxes[:, :2] + boxes[:, 2:])
        x, y = xy.T
        columns, errors, period = phase(x - np.median(x), width, np.asarray([c['confianza'] for c in row]))
        support = errors <= .25
        if support.sum() < max(5, len(row) * .71):
            reading.append(row)
            continue
        origin = np.median((x - period * columns)[support])
        existing = set(columns)
        margin = .29 if mode == 'recupera_preciso' else .26
        max_col = max(existing)
        min_col = min(existing)
        guesses = (points[:, 0] - origin) / period
        planned = np.rint(guesses).astype(int)
        residual = abs(planned - guesses)
        interpolated = np.interp(points[:, 0], x, y)
        candidates = np.flatnonzero((residual < margin) & (planned > min_col) & (planned < max_col) &
                                    (abs(points[:, 1] - interpolated) < .27 * height))
        additions = []
        for i in sorted(candidates, key=lambda j: residual[j] - .4 * supplement[j]['confianza']):
            if i in used or planned[i] in existing:
                continue
            if np.linalg.norm((xy - points[i]) / [width, height], axis=1).min() < .61:
                continue
            if not (planned[i] - 1 in existing or planned[i] + 1 in existing):
                continue
            existing.add(planned[i])
            used.add(i)
            additions.append(supplement[i])
        reading.append(sorted(row + additions, key=lambda c: c['caja'][0] + c['caja'][2]))
    if not used:
        return None
    return result(reading, old['zoom']) | {'ruta_centros': mode, 'prueba_presencia': old['prueba_presencia'], 'rechazo': False}


def potential(reference):
    old = reference['anterior']
    scene = reference['escena']
    return (old.get('motivo_rechazo') != 'tinta' and (scene['tono'] <= 168 or scene['trama'] >= .58 or
            (scene['contraste'] <= 3.8 and old['prueba_presencia']['media_fuerte'] < .88)))


def condition(reference, rule):
    scene = reference['escena']
    if scene['trama'] >= rule['trama']:
        return 'pantalla'
    if scene['tono'] <= rule['tono'] or (scene['tono'] <= 153 and scene['contraste'] < rule['contraste']):
        return 'luz_debil'
    return None


def selected(reference, suggestions, rule):
    old = reference['anterior']
    group = condition(reference, rule) if potential(reference) else None
    mode = rule.get(group)
    candidate = suggestions.get(mode)
    if candidate:
        if mode in RECOVERY:
            return candidate
        stats, prior = candidate['prueba_presencia'], old['prueba_presencia']
        count, n = candidate['celdas'], old['celdas']
        good_count = max(5, .67 * n) <= count <= max(58, 1.82 * n + 25)
        without_old = n < 10 and count >= 8 and stats['media_fuerte'] >= .90
        regular = stats['filas_consistentes'] >= rule['filas'] and stats['media_fuerte'] >= rule['prueba']
        if ((good_count and stats['peso'] >= .48 * prior['peso']) or without_old) and regular:
            return candidate
    return old | {'ruta_centros': 'zoom_anterior'}


def recognize(detector, zoom, engine, image, prior, rule, individual=False):
    label = condition(prior, rule)
    old = prior['anterior'] | {'ruta_centros': 'zoom_anterior'}
    names = ('centros', *detector) if individual else ('centros',)
    if not potential(prior) or label is None or rule[label] == 'zoom_anterior':
        return {name: old for name in names}
    route = rule[label]
    arrays, clean = analyze(detector, zoom, image, individual)
    source = RECOVERY.get(route, route)
    output = {}
    for name, arr in arrays.items():
        pos = verified(engine, image, clean, old, decode(arr, source), source)
        proposed = recover(old, pos, route) if route in RECOVERY else pos
        output[name] = selected(prior, {route: proposed}, rule)
    return output
