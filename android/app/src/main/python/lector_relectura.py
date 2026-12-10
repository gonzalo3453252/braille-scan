"""Relee mosaicos sobrepuestos y conserva las celdas del prototipo cuando concuerdan."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
import tensores_ocr as torch

from contraste_claridad import weak_light
from lector_centros import decode, magnify, merge, peaks, recover, verified
from lector_claridad import inspect_scene
from lector_meta5 import result
from red_centros import features
from reticula import coordinates, phase, row_groups


TILE = 448
ROUTES = ('renglones', 'voto_estricto', 'voto_recupera', 'relectura')
BITS = ((np.arange(64)[:, None] >> np.arange(6)) & 1) * 2 - 1


def tiles(pixels):
    height, width = pixels.shape
    padded = cv2.copyMakeBorder(pixels, 0, max(0, TILE-height), 0, max(0, TILE-width), cv2.BORDER_REFLECT_101)
    h, w = padded.shape
    yy = np.unique(np.linspace(0, h-TILE, max(1, 1+(h-TILE+334)//335), dtype=int))
    xx = np.unique(np.linspace(0, w-TILE, max(1, 1+(w-TILE+334)//335), dtype=int))
    for y in yy:
        for x in xx:
            yield (x, y), padded[y:y+TILE, x:x+TILE], (w > x+TILE, h > y+TILE)


@torch.inference_mode()
def passes(dets, radiance, individual):
    maps = {'relectura': []}
    if individual:
        maps.update({name: [] for name in dets})
    for scale, raster in radiance:
        sized = raster if scale == 1 else cv2.resize(raster, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        pack = list(tiles(sized))
        found = {label: ([], []) for label in maps}
        for start in range(0, len(pack), 3):
            slab = pack[start:start+3]
            args = torch.from_numpy(np.stack([features(patch) for _, patch, _ in slab])).contiguous(memory_format=torch.channels_last)
            runs = {seed: network(args).cpu() for seed, network in dets.items()}
            joint = torch.stack(tuple(runs.values())).mean(dim=0)
            for name, output in ((runs if individual else {}) | {'relectura': joint}).items():
                vertices, certainty = found[name]
                for field, (offset, _, farther) in zip(output, slab, strict=True):
                    q, p = peaks(field, 1., (TILE, TILE))
                    center = q.mean(axis=1)
                    o = np.asarray(offset, np.float32)
                    low = np.where(o > 0, 31, 0)
                    high = np.where(farther, TILE - 30, np.array(sized.shape[::-1]) - o)
                    valid = np.all((center >= low) & (center < high), axis=1)
                    vertices.append((q[valid]+o) / scale)
                    certainty.append(p[valid])
        for name, (vertices, certainty) in found.items():
            maps[name].append((np.concatenate(vertices), np.concatenate(certainty)))
    return {name: merge(blends) for name, blends in maps.items()}


def analyze(dets, zoom, pixels, individual=False):
    cleaned, scene = inspect_scene(pixels)
    # Preserve the native relief and revisit small or faint cells with local exposure compensation.
    bright = weak_light(cleaned)
    views = ((1., cleaned), (1.18, bright)) if scene['tono'] <= 154 else (((1., cleaned), (1.23, cleaned)))
    anchors = passes(dets, views, individual)
    evidence = {}
    for name, (quads, scores) in anchors.items():
        active = scores >= .35
        q, strength = quads[active], scores[active]
        boxes = np.c_[q.min(axis=1), q.max(axis=1)]
        predictions = magnify(zoom, pixels, cleaned, q)
        evidence[name] = (boxes, strength, predictions)
    return evidence, cleaned


def reorder(lines):
    cells = [cell for row in lines for cell in row]
    if len(cells) < 23 or len(lines) < 3:
        return lines
    boxes = np.asarray([c['caja'] for c in cells])
    quality = np.asarray([c['confianza'] for c in cells])
    poses = np.c_[boxes, quality, BITS[[c['patron'] for c in cells]]]
    level, width, height, orientation = coordinates(poses)
    if orientation is None or np.ptp(level) < 2.9 * height:
        return lines
    ranks, error = phase(level, quality**2, height*np.linspace(1.05,2.0,52), .22)
    core = error <= .25
    if (quality[core]**2).sum() < .78*(quality**2).sum() or len(set(ranks[core])) < 3:
        return lines
    coordinates_x = boxes[:, 0]+boxes[:, 2]
    groups = {rank: np.flatnonzero((ranks == rank) & core).tolist() for rank in sorted(set(ranks[core]))}
    # Keep unaligned detections in their closest fitted row. This view never drops a cell.
    levels = {rank: float(np.median(level[ids])) for rank, ids in groups.items()}
    size = sum(len(row) >= 3 for row in groups.values())
    if size < .72 * sum(len(row) >= 3 for row in lines) or size > len(lines) + 2:
        return lines
    for i in np.flatnonzero(~core):
        closest = min(levels, key=lambda r: abs(levels[r]-level[i]))
        if abs(levels[closest]-level[i]) > .64*height:
            return lines
        groups[closest].append(int(i))
    return [[cells[i] for i in sorted(ids, key=lambda j: coordinates_x[j])] for ids in groups.values()]


def vote(lines, evidence, confidence):
    boxes, strengths, probabilities = evidence
    if not lines or not len(boxes):
        return lines
    positions = (boxes[:, :2]+boxes[:, 2:])*.5
    old_boxes = np.asarray([c['caja'] for row in lines for c in row])
    size = np.maximum([7., 10.], np.median(old_boxes[:, 2:]-old_boxes[:, :2], axis=0))
    tree = cKDTree(positions / size)
    shadows, nearest = tree.query((old_boxes[:, :2]+old_boxes[:, 2:])/(2*size), k=1)
    patterns = probabilities[:, 1:].argmax(axis=1)+1
    offset = 0
    output = []
    for line in lines:
        row = []
        for cell in line:
            j = nearest[offset]
            new = int(patterns[j])
            old = cell['patron']
            value = probabilities[j, new]
            limit = confidence + .10*max(0., cell['confianza']-.64)
            if (old != new and shadows[offset] <= .27 and strengths[j] >= .51 and
                    value >= limit and value >= 3.1*probabilities[j, old]):
                cell = cell | {'patron': new}
            row.append(cell)
            offset += 1
        output.append(row)
    return output


def same_positions(lines, old, route):
    if not lines:
        return None
    return result(lines, old['zoom']) | {'ruta_relectura': route, 'prueba_presencia': old['prueba_presencia'], 'rechazo': old['rechazo']}


def candidates(engine, image, clean, old, features_):
    if old.get('motivo_rechazo') == 'tinta':
        return {}
    locations = decode(features_, 'guiado_conservador')
    proposed = verified(engine, image, clean, old, locations, 'relectura')
    options = {'relectura': proposed | {'ruta_relectura': 'relectura'}} if proposed else {}
    if old['celdas']:
        orderly = reorder(old['renglones'])
        options['renglones'] = same_positions(orderly, old, 'renglones')
        confirmed = vote(orderly, features_, .86)
        options['voto_estricto'] = same_positions(confirmed, old, 'voto_estricto')
        extra = recover(same_positions(vote(orderly, features_, .79), old, 'voto_recupera'), proposed, 'recupera_preciso')
        options['voto_recupera'] = extra | {'ruta_relectura': 'voto_recupera'} if extra else same_positions(
            vote(orderly, features_, .79), old, 'voto_recupera')
    return options


def mode(reference, rule):
    old = reference['anterior']
    scene = reference['escena']
    if old.get('motivo_rechazo') == 'tinta':
        return None
    if scene['trama'] >= rule['trama']:
        return 'pantalla'
    if scene['tono'] <= rule['tono']:
        return 'luz_debil'
    if rule.get('foto_frontal') and old['celdas'] < 15 and scene['contraste'] >= 3.2:
        return 'luz_debil'
    return None


def select(reference, options, rule):
    group = mode(reference, rule)
    old = reference['anterior']
    selected = rule.get(group)
    picked = options.get(selected)
    if picked and selected == 'relectura':
        evidence = picked['prueba_presencia']
        prior = old['prueba_presencia']
        if (evidence['media_fuerte'] < rule['prueba'] or evidence['filas_consistentes'] < .67 or
                picked['celdas'] < max(7, .82*old['celdas']) or (old['celdas'] >= 12 and
                evidence['peso'] < 1.12*prior['peso'])):
            picked = None
    return picked or old | {'ruta_relectura': 'zoom_anterior'}


def read_new(dets, zoom, engine, image, prior, rule, individual=False):
    old = prior['anterior']
    group = mode(prior, rule)
    choices = ('relectura', *dets) if individual else ('relectura',)
    if group is None or rule.get(group) == 'zoom_anterior':
        return {name: old | {'ruta_relectura': 'zoom_anterior'} for name in choices}
    if rule.get(group) == 'renglones':
        found = same_positions(reorder(old['renglones']), old, 'renglones')
        return {name: select(prior, {'renglones': found}, rule) for name in choices}
    arrays, cleaner = analyze(dets, zoom, image, individual)
    return {name: select(prior, candidates(engine, image, cleaner, old, proposals), rule)
            for name, proposals in arrays.items()}
