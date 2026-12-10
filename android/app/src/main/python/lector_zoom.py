"""Zoom de seis puntos en las celdas detectadas y en huecos de renglones consistentes."""
import json

import numpy as np
import tensores_ocr as torch

from contraste_claridad import weak_light
from lector_claridad import checked, inspect_scene, make_reading, read_claridad, reliability
from lector_doble_cara import zoom_cells
from lector_meta5 import choose_zoom, ordered, raw_scales, result
from red_zoom import crop, predict_crops
from reticula_zoom import layout
from tipo_pagina import probability


DECODERS = {
    'estricto': (.64, 2.1, .88, .91, .60),
    'equilibrado': (.47, 1.52, .73, .79, .69),
    'amplio': (.34, 1.25, .61, .70, .82),
}
PATHS = {'base': ('base', False), 'reticula': ('base', True), 'realce': ('realce', True)}


def fixed_models(directory):
    model = torch.jit.load(str(directory / 'modelo_robusto.pt'), map_location='cpu').eval()
    verifier = torch.jit.load(str(directory / 'detector_braille.pt'), map_location='cpu').eval()
    optics = json.loads((directory / 'configuracion_robusta.json').read_text(encoding='utf-8'))['lectura']
    filter_ = json.loads((directory / 'configuracion_claridad.json').read_text(encoding='utf-8'))
    assert not filter_.get('activar_especialista', False)
    return model, verifier, optics, filter_


def anchor_view(model, image):
    scales = (.48, .59, .72, .88, 1.08, 1.29, 1.52)
    output = raw_scales({'modelo': model}, image, scales=scales)['conjunto']
    factor = choose_zoom(output, 'filas')
    selected = zoom_cells(output, factor, True)
    groups, _ = ordered(selected, image.shape, .34, 'vertical')
    return [row for row in groups if len(row) >= 3 or max(c['confianza'] for c in row) >= .73]


def prepare(frozen, pixels):
    model, verifier, optics, filters = frozen
    original = read_claridad(model, optics, {}, {'conjunto': verifier}, pixels, filters)['conjunto']
    clean, scene = inspect_scene(pixels)
    routes = {'base': original['renglones']}
    strength = original['prueba_presencia']['media_fuerte']
    eligible = (scene['tono'] <= 165 or scene['trama'] >= .58 or (scene['contraste'] <= 3.30 and strength <= .87))
    if original.get('motivo_rechazo') != 'tinta' and eligible:
        routes['realce'] = anchor_view(model, weak_light(clean))
    return {'original': original, 'escena': scene, 'candidatas': routes}


def observations(models, image, prepared, names=PATHS):
    clean, _ = inspect_scene(image)
    pixels = np.stack((image, clean), axis=-1)
    results = {}
    for name in names:
        view, grid = PATHS[name]
        metadata, positions = layout(prepared['candidatas'].get(view, []), image.shape, grid)
        if not len(positions):
            continue
        # Average several small shifts to reduce sensitivity to the center proposed by the detector.
        step = (positions[:, 1:2] - positions[:, :1]) * .073
        shift_y = (positions[:, 3:4] - positions[:, :1]) * .035
        tta = np.concatenate((positions, positions + step + shift_y, positions - step - shift_y), axis=0)
        patches = crop(pixels, tta)
        per_seed = {label: predict_crops(network, patches).reshape(3, len(positions), 64).mean(axis=0)
                    for label, network in models.items()}
        boxes = np.c_[positions.min(axis=1), positions.max(axis=1)]
        results[name] = (metadata, boxes, per_seed | {'zoom_celda': np.mean(list(per_seed.values()), axis=0)})
    return results, clean


def decode(metadata, boxes, dist, path, params):
    change, margin, blanks, insertion, low_confidence = params
    predictions = 1 + np.argmax(dist[:, 1:], axis=1)
    strongest = dist[np.arange(len(dist)), predictions]
    grid = path != 'base'
    rows = []
    decisions = []
    offset = 0
    for row in metadata:
        count_anchors = sum(c is not None for c, _ in row)
        accepted = []
        certainty = []
        for cell, source in row:
            at = offset
            offset += 1
            pattern, p = int(predictions[at]), float(strongest[at])
            blank = float(dist[at, 0])
            if cell is None:
                needed = max(.83, insertion + .08) if source == 'borde' else insertion
                if count_anchors >= 5 and p >= needed and blank < .13:
                    accepted.append({'patron': pattern, 'caja': boxes[at].tolist(), 'confianza': p})
                    certainty.append(p)
            else:
                if grid and blank >= blanks and (path == 'realce' or cell['confianza'] <= low_confidence):
                    continue
                old = cell['patron']
                use_pattern = (p >= change and p >= margin * dist[at, old] and p > 1.05 * blank)
                if old != pattern and use_pattern:
                    accepted.append(cell | {'patron': pattern})
                else:
                    accepted.append(cell)
                certainty.append(float(dist[at, accepted[-1]['patron']]))
        if accepted and (path != 'realce' or len(accepted) >= 3 or max(certainty) >= .90):
            rows.append(accepted)
            decisions.extend(certainty)
    return rows, float(np.mean(decisions)) if decisions else 0.


def checked_read(engine, pixels, clean, original, reading):
    if not reading['celdas']:
        return None
    verifier, filters = engine[1], engine[3]
    measurement = make_reading(reading, clean, [verifier])
    measurement = checked(measurement, reading['ruta_zoom'], filters['seleccion'])
    if not measurement['celdas']:
        return None
    if not original['celdas'] and filters.get('tinta') and probability(pixels, filters['tinta']) >= filters['tinta']['umbral']:
        return None
    return measurement


def candidate(engine, image, clean, prepared, encoded, view, decoder, label='zoom_celda'):
    meta, boxes, probabilities = encoded[view]
    rows, approval = decode(meta, boxes, probabilities[label], view, DECODERS[decoder])
    original = prepared['original']
    reading = result(rows, original['zoom']) | {'ruta_zoom': f'{view}_{decoder}', 'calidad_celdas': approval}
    if view == 'base' and original['celdas'] == reading['celdas']:
        # This route changes only dot patterns. The ink and presence checks already used these exact positions.
        return reading | {'prueba_presencia': original['prueba_presencia'], 'rechazo': original['rechazo']}
    return checked_read(engine, image, clean, original, reading)


def scene_mode(prepared, rule):
    scene = prepared['escena']
    if scene['trama'] >= rule['trama']:
        return 'pantalla'
    if scene['tono'] <= rule['tono'] and (scene['tono'] <= 142 or scene['contraste'] <= 3.7):
        return 'luz_debil'
    return None


def select(prepared, reads, rule):
    original = prepared['original']
    kind = scene_mode(prepared, rule)
    if not kind or original.get('motivo_rechazo') == 'tinta':
        return original | {'ruta_zoom': 'anterior'}
    view, decoder = rule[kind]
    proposed = reads.get((view, decoder))
    if not proposed or proposed['rechazo'] or not proposed['celdas']:
        return original | {'ruta_zoom': 'anterior'}
    if view == 'base':
        return proposed
    count = proposed['celdas']
    presence = proposed['prueba_presencia']
    safe = max(5, .73 * original['celdas']) <= count <= max(45, 1.39 * original['celdas'] + 14)
    validated = (proposed['calidad_celdas'] >= rule['calidad'] and presence['media_fuerte'] >= .73 and
                 presence['filas_consistentes'] >= .57 and reliability(proposed) >= rule['ganancia'] * reliability(original))
    return proposed if safe and validated else original | {'ruta_zoom': 'anterior'}


def recognize(engine, models, pixels, prepared, rule):
    kind = scene_mode(prepared, rule)
    original = prepared['original']
    view, decoder = rule[kind] if kind else ('anterior', 'estricto')
    if view == 'anterior' or original.get('motivo_rechazo') == 'tinta':
        return {label: original | {'ruta_zoom': 'anterior'} for label in ('zoom_celda', *models)}
    observations_, clean = observations(models, pixels, prepared, [view])
    results = {}
    for label in ('zoom_celda', *models):
        proposal = {} if view not in observations_ else {(view, decoder): candidate(engine, pixels, clean, prepared,
                                                                                     observations_, view, decoder, label)}
        results[label] = select(prepared, proposal, rule)
    return results
