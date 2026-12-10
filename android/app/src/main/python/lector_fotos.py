"""Lector multiescala para fotografías de celdas en relieve."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
import tensores_ocr as torch

from lector_doble_cara import fill_gaps
from lector_meta5 import result
from red_centros import REG_SCALE, STRIDE, features
from reticula import align, support


SEEDS = (42, 123, 2026)
SCALES = (.39, .54, .73, .99, 1.32, 1.72)
KEYS = ('conjunto', *map(str, SEEDS))


def peak_boxes(field, shape, ratio):
    scores = 1 / (1 + np.exp(-np.clip(field[0], -20., 20.)))
    strong = (scores == cv2.dilate(scores, np.ones((3, 3), np.uint8))) & (scores >= .19)
    y, x = np.where(strong)
    offset = np.c_[x, y].astype(np.float32) * STRIDE - 24
    quad = (offset[:, None] + REG_SCALE * field[1:9, y, x].T.reshape(-1, 4, 2)) / ratio
    low, high = quad.min(axis=1), quad.max(axis=1)
    centers, sides = (low+high)*.5, high-low
    w, h = sides.T * ratio
    keep = (w >= 6.) & (h >= 9.) & (w <= 36.) & (h <= 56.) & (h > .75*w) & (h < 3*w)
    keep &= np.all((centers >= 1) & (centers <= np.asarray(shape[::-1])-2), axis=1)
    return np.column_stack((low, high, scores[y, x], field[9:, y, x].T))[keep].astype(np.float32)


@torch.inference_mode()
def detect(models, image, individual=True, scales=SCALES):
    output = {name: [] for name in (KEYS if individual else KEYS[:1])}
    for ratio in scales:
        resized = cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC)
        padded = cv2.copyMakeBorder(resized, 24, 24, 24, 24, cv2.BORDER_REFLECT_101)
        inputs = torch.from_numpy(features(padded)[None]).contiguous(memory_format=torch.channels_last)
        fields = {key: model(inputs)[0].numpy() for key, model in models.items()}
        estimates = {'conjunto': np.mean(list(fields.values()), axis=0)}
        if individual:
            estimates.update(fields)
        for key, value in estimates.items():
            output[key].append(peak_boxes(value, image.shape, ratio))
    return output


def strength(values):
    if len(values) < 4:
        return 0.
    return support(values)


def fuse(neighboring, reference):
    total = np.concatenate(neighboring)
    if not len(total):
        return total
    core = reference[reference[:, 4] >= .45]
    if len(core) < 5:
        core = total
    size = np.maximum([4, 6], np.median(core[:, 2:4]-core[:, :2], axis=0))
    centers = (total[:, :2]+total[:, 2:4])/(2*size)
    halves = np.cumsum([0]+[len(a) for a in neighboring])
    original = np.repeat(np.arange(len(neighboring)), np.diff(halves))
    is_reference = np.repeat([a is reference for a in neighboring], np.diff(halves))
    near = cKDTree(centers).query_ball_point(centers, .42)
    remaining = np.ones(len(total), dtype=bool)
    rank = total[:, 4] + .05*is_reference
    fused = []
    for index in np.argsort(-rank, kind='stable'):
        if not remaining[index]:
            continue
        group = np.asarray(near[index], dtype=int)
        group = group[remaining[group]]
        remaining[group] = False
        weights = (total[group, 4] ** 2)*(1.+.27*is_reference[group])
        values = np.average(total[group], axis=0, weights=weights)
        corroboration = len(np.unique(original[group])) > 1
        values[4] = rank[index] - .05*is_reference[index] + (.04 if corroboration else -.04*(not is_reference[index]))
        fused.append(values)
    return np.asarray(fused, dtype=np.float32)


def choose_scale(observations, merge=True):
    quality = np.asarray([strength(v) for v in observations])
    best = int(quality.argmax())
    base = observations[best]
    if merge:
        neighbors = [a for i, a in enumerate(observations) if abs(i-best) <= 1 and quality[i] >= quality[best]*.40]
        base = fuse(neighbors, base)
    return base, SCALES[best], float(quality[best])


def flat_rows(cells, tolerance):
    """Agrupa por la altura central, como en el protocolo original V5."""
    if not len(cells):
        return []
    centers = (cells[:, :2]+cells[:, 2:4])*.5
    height = np.median(cells[:, 3]-cells[:, 1])
    grouped, y_med = [], []
    for i in np.lexsort((centers[:, 0], centers[:, 1])):
        eligible = [(abs(centers[i, 1]-loc), j) for j, loc in enumerate(y_med) if abs(centers[i, 1]-loc) <= tolerance*height]
        if eligible:
            _, j = min(eligible)
            grouped[j].append(i)
            y_med[j] = np.median(centers[grouped[j], 1])
        else:
            grouped.append([i])
            y_med.append(centers[i, 1])
    patterns = (cells[:, 5:] >= 0) @ (1 << np.arange(6))
    return [[{'caja': cells[i, :4].tolist(), 'confianza': float(cells[i, 4]), 'patron': int(patterns[i])}
             for i in sorted(grouped[j], key=lambda k: centers[k, 0])] for j in np.argsort(y_med, kind='stable')]


def decode(values, zoom, threshold, geometry, shift=0.):
    selected = values[(values[:, 4] >= threshold) & (values[:, 5:].max(axis=1) >= shift)].copy()
    selected[:, 5:] -= shift
    if geometry == 'plana':
        rows = flat_rows(selected, .70)
    else:
        rows, _ = align(selected, threshold, geometry)
    return result(rows, zoom)


def complete_regions(observations, main, zoom, threshold, regional_floor):
    """Amplía la detección en zonas que se ven mejor a otra escala."""
    good = main[main[:, 4] >= threshold]
    if len(good) < 8:
        return main
    pivot = SCALES.index(zoom)
    dimensions = np.maximum([4., 6.], np.median(good[:, 2:4]-good[:, :2], axis=0))
    anchors = (good[:, :2]+good[:, 2:4])*.5
    anchor_tree = cKDTree(anchors/dimensions)
    options = [main]
    for i, view in enumerate(observations):
        if i == pivot or abs(i-pivot) > 2 or len(view) < 8:
            continue
        cells = view[(view[:, 4] >= regional_floor) & (view[:, 5:].max(axis=1) >= .83)]
        if len(cells) < 8:
            continue
        sizes = cells[:, 2:4]-cells[:, :2]
        positions = (cells[:, :2]+cells[:, 2:4])*.5
        unit = np.maximum([4., 6.], np.median(sizes, axis=0))
        _, neighbors = cKDTree(positions/unit).query(positions/unit, k=min(13, len(cells)))
        delta = (positions[neighbors]-positions[:, None])/sizes[:, None]
        sides = np.abs(delta[:, :, 0])
        relative = sizes[neighbors]/sizes[:, None]
        same_line = (sides >= .9) & (sides <= 3.3) & (np.abs(delta[:, :, 1]) <= .30 + .105*sides)
        same_line &= np.all((relative > .74) & (relative < 1.34), axis=2)
        separated = anchor_tree.query(positions/dimensions)[0] > .61
        agreed = (same_line.sum(axis=1) >= 3) | ((same_line.sum(axis=1) >= 2) & (cells[:, 4] >= regional_floor+.14))
        extras = cells[agreed & separated].copy()
        extras[:, 4] = np.maximum(extras[:, 4]-.13, threshold+.005)
        if len(extras):
            options.append(extras)
    if len(options) == 1:
        return main
    return fuse(options, main)


def recover(observations, policy):
    values, zoom, _ = choose_scale(observations, policy['fusionar'])
    threshold = policy['umbral']
    shift = policy['sesgo_puntos']
    if 'umbral_regional' in policy:
        values = complete_regions(observations, values, zoom, threshold, policy['umbral_regional'])
    primary = decode(values, zoom, threshold, policy['geometria'], shift)
    floor = policy.get('huecos_umbral')
    if floor is None or not primary['celdas']:
        return primary
    pivot = SCALES.index(zoom)
    candidates = [a for i, a in enumerate(observations) if abs(i-pivot) <= policy['huecos_vecinas'] and len(a)]
    if not candidates:
        return primary
    weak = np.concatenate(candidates).copy()
    weak = weak[(weak[:, 4] >= floor) & (weak[:, 5:].max(axis=1) >= shift+.35)]
    if not len(weak):
        return primary
    anchors = np.asarray([cell['caja'] for row in primary['renglones'] for cell in row])
    size = np.maximum([4, 6], np.median(anchors[:, 2:]-anchors[:, :2], axis=0))
    existing = cKDTree((anchors[:, :2]+anchors[:, 2:])/(2*size))
    apart = existing.query((weak[:, :2]+weak[:, 2:4])/(2*size))[0] > .56
    weak = weak[apart]
    weak[:, 5:] -= shift
    weak[:, 4] = np.minimum(weak[:, 4], threshold-.01)
    rows = fill_gaps(primary['renglones'], weak, threshold)
    return result(rows, zoom)


def reading(values):
    return ''.join(chr(0x2800+c['patron']) for row in values['renglones'] for c in row if c['patron'])
