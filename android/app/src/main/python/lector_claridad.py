"""Lector experimental de braille, con recuperación óptica y rechazo de falsos positivos."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch

from contraste_claridad import local_screen, scene_metrics, weak_light
from evidencia import confidence
from lector_meta5 import raw_scales, result
from lector_robusto import basic, choose_alternative, read_models, rerender
from perfiles_opticos import geometry_quality, source_coordinates
from restauracion import remove_moire
from tipo_pagina import probability


def evidence_metadata(nets, pixels, lines, zoom):
    scores = confidence(nets, pixels, lines, zoom)
    count, mass = geometry_quality(lines)
    typical = 0.
    adjacent = []
    for row in lines:
        if len(row) < 2:
            continue
        boxes = np.asarray([c['caja'] for c in row])
        centers = .5 * (boxes[:, :2] + boxes[:, 2:])
        size = np.median(boxes[:, 2:] - boxes[:, :2], axis=0)
        dist = abs(np.diff(centers, axis=0)) / np.maximum(1, size)
        adjacent.extend(((dist[:, 0] >= .82) & (dist[:, 0] <= 3.6) & (dist[:, 1] <= .58)).tolist())
    if adjacent:
        typical = float(np.mean(adjacent))
    coherent = sum(len(row) for row in lines if len(row) >= 4) / max(1, count)
    scores.update({'celdas': count, 'peso': float(mass), 'alineacion_vecinos': typical, 'filas_consistentes': coherent})
    return scores


def make_reading(reading, raster, classifiers):
    return reading | {'prueba_presencia': evidence_metadata(classifiers, raster, reading['renglones'], reading['zoom'])}


def decode_options(nets, raster, configs, individual=False):
    choices = raw_scales(nets, raster, individual=individual)
    guide = next(iter(configs.values()))
    _, _, cells = basic(raster, choices['conjunto'], guide)
    rectify = rerender(raster, cells) if guide['enderezar'] else None
    recaptured = None
    if rectify is not None:
        straight, inverse = rectify
        recaptured = raw_scales(nets, straight, individual=individual)
    outputs = {label: {} for label in configs}
    for label, config in configs.items():
        for name, predictions in choices.items():
            fixed = basic(raster, predictions, config)
            alternative = None
            if recaptured is not None:
                lines, factor, _ = basic(straight, recaptured[name], config)
                alternative = (source_coordinates(lines, inverse), factor)
            (lines, zoom), accepted = choose_alternative(fixed[:2], alternative, config['enderezar'])
            outputs[label][name] = result(lines, zoom) | {'rectificada': accepted}
    return outputs


def decode_specialists(nets, raster, config, individual=False):
    return decode_options(nets, raster, {'actual': config}, individual)['actual']


def inspect_scene(pixels):
    clean, periodic = remove_moire(pixels)
    tone, contrast, stronger = scene_metrics(pixels, clean, periodic)
    return clean, {'tono': tone, 'contraste': contrast, 'trama': stronger}


def views(clean, pixels, scene, uncertain=False):
    tone, contrast, periodic = (scene[key] for key in ('tono', 'contraste', 'trama'))
    low = tone < 166 and (tone < 145 or contrast < 3.5)
    screen = periodic >= .78
    if screen or uncertain:
        reconstructed, _, extra = local_screen(pixels)
        if extra >= .40:
            clean = reconstructed
    if screen or low or uncertain:
        return {'restaurada': clean, 'realzada': weak_light(clean)}
    return {'restaurada': clean}


def triggers(scene, rule, baseline):
    return (scene['trama'] >= rule['trama'] or scene['tono'] <= rule['luz'] or
            (scene['contraste'] < rule['contraste'] and scene['tono'] <= 170) or
            baseline['prueba_presencia']['media_fuerte'] < rule['incierta'])


def reliability(entry):
    e = entry['prueba_presencia']
    return e['peso'] * (.38 + .62 * e['media_fuerte']) * (.68 + .32 * e['alineacion_vecinos'])


def decide(old, variants, scene, rule):
    selected, route = old, 'anterior'
    if variants and triggers(scene, rule, old):
        if rule['vista'] == 'confianza':
            view, challenger = max(variants.items(), key=lambda p: reliability(p[1]))
        else:
            view = rule['vista'] if rule['vista'] in variants else 'restaurada'
            challenger = variants[view]
        previous = old['prueba_presencia']
        proposed = challenger['prueba_presencia']
        growth = proposed['celdas'] <= 1.48 * previous['celdas'] + 11
        sparse = (previous['celdas'] < 24 and proposed['media_fuerte'] >= .89 and
                  proposed['filas_consistentes'] >= .66 and proposed['peso'] > 1.65 * previous['peso'] and
                  (scene['trama'] >= rule['trama'] or scene['tono'] <= rule['luz']))
        proof = proposed['media_fuerte'] >= rule['minimo']
        improvement = reliability(challenger) >= rule['ganancia'] * reliability(old)
        if proof and improvement and (growth or sparse or previous['media_fuerte'] <= .55):
            selected, route = challenger, view
    return checked(selected, route, rule)


def checked(reading, route, rule):
    score = reading['prueba_presencia']
    reject = False
    if reading['celdas'] and rule['rechazo']:
        levels = rule['rechazo']
        reject = score['media_fuerte'] < levels['fuerte'] and score['pico'] < levels['pico']
        if levels['filas'] and score['celdas'] >= 12 and score['pico'] < .932:
            reject |= (score['filas_consistentes'] < levels['filas'] and score['alineacion_vecinos'] < .68)
    if reject:
        reading = reading | result([], reading['zoom'])
    return reading | {'ruta': route, 'rechazo': reject}


def read_claridad(old, previous, specialists, evidences, pixels, config, individual=False, frozen=None):
    restored, measures = inspect_scene(pixels)
    if frozen is None:
        frozen = read_models({'publicado': old}, pixels, previous)['conjunto']
    parents = {'conjunto': make_reading(frozen, restored, list(evidences.values()))}
    if individual:
        parents.update({name: make_reading(frozen, restored, [verify]) for name, verify in evidences.items()})
    alternatives = {name: {} for name in parents}
    if config.get('activar_especialista', True) and triggers(measures, config['seleccion'], parents['conjunto']):
        first = parents['conjunto']['prueba_presencia']
        uncertain = first['celdas'] < 10 or first['media_fuerte'] < .57
        for stage, raster in views(restored, pixels, measures, uncertain).items():
            for name, created in decode_specialists(specialists, raster, config['especialista'], individual=individual).items():
                verifying = list(evidences.values()) if name == 'conjunto' else [evidences[name]]
                alternatives[name][stage] = make_reading(created, raster, verifying)
    ans = {name: decide(parent, alternatives[name], measures, config['seleccion']) for name, parent in parents.items()}
    ink = config.get('tinta')
    if ink and any(variant['celdas'] for variant in ans.values()):
        printed = probability(pixels, ink)
        if printed >= ink['umbral']:
            for name, reading in ans.items():
                if reading['celdas']:
                    ans[name] = reading | result([], reading['zoom']) | {'rechazo': True, 'motivo_rechazo': 'tinta'}
    ans['anterior'] = frozen
    return ans


def read_from_archive(directory, photo, opts):
    if opts.perfil == 'doble-cara':
        from foto_robusta import read_double

        folder = directory / 'doble_cara'
        model = torch.jit.load(str(folder / 'modelo.pt'), map_location='cpu').eval()
        prior = json.loads((folder / 'configuracion.json').read_text(encoding='utf-8'))
        method = None
        if opts.condicion:
            method = json.loads((folder / 'correcciones.json').read_text(encoding='utf-8'))['metodos'][opts.condicion]
        return read_double(model, photo, prior['lectura'] | {'polaridad': prior['polaridad_experimental']}, method)
    model = torch.jit.load(str(directory / 'modelo_robusto.pt'), map_location='cpu').eval()
    previous = json.loads((directory / 'configuracion_robusta.json').read_text(encoding='utf-8'))['lectura']
    rule = json.loads((directory / 'configuracion_claridad.json').read_text(encoding='utf-8'))
    specialists = {}
    if rule.get('activar_especialista', True):
        specialists['paquete'] = torch.jit.load(str(directory / 'modelo_claridad.pt'), map_location='cpu').eval()
    reject = torch.jit.load(str(directory / 'detector_braille.pt'), map_location='cpu').eval()
    reading = read_claridad(model, previous, specialists, {'paquete': reject}, photo, rule)
    return reading['conjunto']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('foto', type=Path)
    parser.add_argument('--perfil', choices=('general', 'doble-cara'), default='general')
    parser.add_argument('--condicion', choices=('pantalla', 'luz_debil', 'oblicua', 'desenfoque'))
    parser.add_argument('--json', type=Path)
    opts = parser.parse_args()
    if opts.condicion and opts.perfil != 'doble-cara':
        parser.error('--condicion requiere --perfil doble-cara')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with Image.open(opts.foto) as original:
        image = ImageOps.exif_transpose(original).convert('L')
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        result_text = read_from_archive(Path(__file__).resolve().parent, np.asarray(image), opts)
    if opts.json:
        opts.json.write_text(json.dumps(result_text, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    else:
        print(result_text['texto_braille'])
