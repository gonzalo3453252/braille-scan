"""Prototipo de lectura de la cara visible de una página de braille de seis puntos."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial import cKDTree
import tensores_ocr as torch

from filtro_reverso import filter_lines, relative, relief_strength
from geometria_foto import order_cells, page_seams
from lector_relieve import decode_cells, relief


SCALES = (.60, .69, .79, .90, 1.03)


@torch.inference_mode()
def read_all_scales(models, pixels, ensemble=False):
    predictions = {name: {} for name in models}
    if ensemble:
        predictions['conjunto'] = {}
    for factor in SCALES:
        gray = cv2.resize(pixels, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
        channels = torch.from_numpy(relief(gray)[None]).contiguous(memory_format=torch.channels_last)
        outputs = {name: model(channels)[0] for name, model in models.items()}
        if ensemble:
            outputs['conjunto'] = torch.stack(list(outputs.values())).mean(dim=0)
        for name, output in outputs.items():
            cells = decode_cells(output, .14)
            cells[:, :4] /= factor
            predictions[name][factor] = cells
    return predictions


def read_scales(model, pixels):
    return read_all_scales({'modelo': model}, pixels)['modelo']


def scale_quality(cells, kind):
    if not len(cells):
        return -1.
    scores = cells[:, 4]
    is_cell = (cells[:, 5:] >= 0).any(axis=1)
    certainty = np.tanh(np.abs(cells[:, 5:]) / 3).mean(axis=1)
    strong = np.maximum(scores - .32, 0) * is_cell
    if kind == 'detecciones':
        return float(strong.sum())
    if kind == 'confianza':
        return float((strong * certainty).sum())
    return float((strong ** 1.5 * certainty).sum() / math.sqrt(15 + np.count_nonzero(strong)))


def zoom_cells(predictions, factor, multi):
    if not multi:
        return predictions[factor]
    scales = tuple(predictions)
    index = scales.index(factor)
    nearby = scales[max(index - 1, 0):index + 2]
    pools = [predictions[scale] for scale in nearby]
    if not any(len(pool) for pool in pools):
        return predictions[factor]
    points = np.concatenate(pools)
    levels = np.repeat(nearby, [len(pool) for pool in pools])
    scores = points[:, 4]
    ranked = scores + .075 * (levels == factor)
    width, height = 14.6 / factor, 23 / factor
    centers = (points[:, :2] + points[:, 2:4]) / 2
    neighbors = cKDTree(centers / [width, height]).query_ball_point(centers / [width, height], .42)
    used = np.zeros(len(points), dtype=bool)
    combined = []
    for i in np.argsort(-ranked, kind='stable'):
        if used[i]:
            continue
        candidates = np.array(neighbors[i], dtype=int)
        candidates = candidates[~used[candidates]]
        chosen = [local[np.argmax(scores[local])] for scale in nearby
                  if len(local := candidates[levels[candidates] == scale])]
        used[candidates] = True
        if len(chosen) < 2 and levels[i] != factor:
            continue
        weights = scores[chosen] * np.where(levels[chosen] == factor, 1.38, 1.)
        center = np.average(centers[chosen], weights=weights, axis=0)
        dots = np.average(points[chosen, 5:], weights=weights, axis=0)
        confidence = .76 * max(scores[chosen]) + .24 * np.average(scores[chosen], weights=weights)
        combined.append([*(center - [.5 * width, .5 * height]), *(center + [.5 * width, .5 * height]), confidence, *dots])
    return np.array(combined).reshape(-1, 11)


def cells_in_order(locations, shape, floor, seams=()):
    bits = (locations[:, 5:] >= 0) @ (1 << np.arange(6))
    active = (locations[:, 4] >= floor) & (bits > 0)
    centers = (locations[:, :2] + locations[:, 2:4]) / 2
    x, y = centers.T
    for left, mid_x, slope in seams:
        seam = mid_x + slope * (y - shape[0] / 2)
        active &= x > seam if left else x < seam
    boxes, scores, bits, centers = locations[active, :4], locations[active, 4], bits[active], centers[active]
    if not len(boxes):
        return []
    width, height = np.median(boxes[:, 2:] - boxes[:, :2], axis=0)
    keep = np.ones(len(boxes), dtype=bool)
    for index in np.argsort(-scores, kind='stable'):
        if keep[index]:
            dx, dy = np.abs(centers[index] - centers).T
            keep[(dx < .55 * width) & (dy < .64 * height) & (scores < scores[index])] = False
    boxes, scores, bits = boxes[keep], scores[keep], bits[keep]
    result = []
    for line in order_cells(boxes):
        result.append([{'patron': int(bits[i]), 'caja': boxes[i].tolist(), 'confianza': float(scores[i])} for i in line])
    return result


def fill_gaps(lines, locations, floor):
    """Recupera candidatos débiles entre dos celdas alineadas de la misma fila."""
    if len(lines) < 3 or not len(locations):
        return lines
    width, height = np.median(locations[:, 2:4] - locations[:, :2], axis=0)
    adjacent = []
    for row in lines:
        x = [(cell['caja'][0] + cell['caja'][2]) / 2 for cell in row]
        adjacent.extend(np.diff(x))
    pitches = np.array([dx for dx in adjacent if 1.10 * width <= dx <= 2.32 * width])
    if len(pitches) < 9:
        return lines
    pitch = np.median(pitches)
    weak = locations[(locations[:, 4] >= .19) & (locations[:, 4] < floor)]
    bits = (weak[:, 5:] >= 0) @ (1 << np.arange(6))
    keep = bits > 0
    weak, bits = weak[keep], bits[keep]
    if not len(weak):
        return lines
    centers = (weak[:, :2] + weak[:, 2:4]) / 2
    inserted = set()
    result = []
    for row in lines:
        amended = []
        for left, right in zip(row, row[1:]):
            amended.append(left)
            a, b = [(np.array(cell['caja'][:2]) + cell['caja'][2:]) / 2 for cell in (left, right)]
            steps = int(round((b[0] - a[0]) / pitch))
            if steps not in (2, 3, 4) or abs((b[0] - a[0]) / steps - pitch) > .18 * pitch:
                continue
            for slot in range(1, steps):
                guess = a + (b - a) * (slot / steps)
                errors = np.abs(centers - guess) / [pitch, height]
                matches = np.flatnonzero((errors[:, 0] < .23) & (errors[:, 1] < .22))
                available = [i for i in matches if i not in inserted]
                if available:
                    winner = max(available, key=lambda i: weak[i, 4] - .38 * errors[i].sum())
                    amended.append({'patron': int(bits[winner]), 'caja': weak[winner, :4].tolist(),
                                    'confianza': float(weak[winner, 4])})
                    inserted.add(winner)
        result.append(amended + row[-1:])
    return result


def read_predictions(predictions, shape, config, seams=()):
    factor = config['zoom']
    if isinstance(factor, str):
        factor = max(predictions, key=lambda scale: scale_quality(predictions[scale], config['zoom']))
    cells = zoom_cells(predictions, factor, config.get('multiescala', False))
    lines = cells_in_order(cells, shape, config['umbral'], seams if config['pliegue'] else ())
    if config.get('recuperar_huecos', False):
        lines = fill_gaps(lines, cells, config['umbral'])
    if config['filas'] and len(lines) >= 6:
        lines = [row for row in lines if len(row) > 2 or max(cell['confianza'] for cell in row) >= .61]
    return lines, factor


def recognize(model, pixels, config):
    predictions = read_scales(model, pixels)
    seams = page_seams(pixels) if config['pliegue'] else ()
    lines, factor = read_predictions(predictions, pixels.shape, config, seams)
    if config.get('contraste_reverso'):
        feature, local, floor = config['contraste_reverso']
        lines = filter_lines(lines, relative(*relief_strength(pixels, lines, feature), local), floor)
    return {'texto_braille': '\n'.join(''.join(chr(0x2800 + cell['patron']) for cell in row) for row in lines),
            'celdas': sum(map(len, lines)), 'renglones': lines, 'zoom': factor}


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('foto', type=Path)
    parser.add_argument('--modelo', type=Path, default=root / 'modelo.pt')
    parser.add_argument('--configuracion', type=Path, default=root / 'configuracion.json')
    parser.add_argument('--filtro-reverso', action='store_true', help='Aplica el filtro experimental de contraste.')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    engine = torch.jit.load(str(args.modelo), map_location='cpu').eval()
    settings = json.loads(args.configuracion.read_text(encoding='utf-8'))
    configuration = settings['lectura']
    if args.filtro_reverso:
        configuration = configuration | {'contraste_reverso': settings['filtro_experimental']}
    with Image.open(args.foto) as original:
        photo = ImageOps.exif_transpose(original).convert('L')
        photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        result = recognize(engine, np.asarray(photo), configuration)
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    else:
        print(result['texto_braille'])
