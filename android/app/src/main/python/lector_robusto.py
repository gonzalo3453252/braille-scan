"""OCR de seis puntos con restauración adaptativa de la captura."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch

from lector_doble_cara import fill_gaps, zoom_cells
from lector_meta5 import after_order, choose_zoom, ordered, raw_scales, result
from perfiles_opticos import geometry_quality, paper_rectify, rectify, source_coordinates
from reclasificar import logits, revised
from restauracion import enhance, remove_moire


RESTORATION = ('directa', 'luminosidad', 'trama', 'adaptativa')


def images(pixels):
    corrected, periodic = remove_moire(pixels)
    norm = pixels.astype(np.float32)
    lowpass = cv2.GaussianBlur(norm, (0, 0), 2.5)
    contrast = float(np.quantile(np.abs(norm - lowpass), .88))
    darkness = float(np.quantile(norm, .68))
    adaptive = enhance(corrected) if darkness < 158 or contrast < 2.9 else corrected
    return {'directa': pixels, 'luminosidad': enhance(corrected), 'trama': corrected, 'adaptativa': adaptive}, periodic


def basic(pixels, predictions, rule):
    factor = choose_zoom(predictions, rule['zoom'])
    candidates = zoom_cells(predictions, factor, rule['fusion'])
    lines, _ = ordered(candidates, pixels.shape, rule['umbral'], rule['geometria'])
    if rule.get('huecos'):
        lines = fill_gaps(lines, candidates, rule['umbral'])
    contrast = rule['contraste']
    if contrast == 'por_exposicion':
        contrast = 'experimental' if np.quantile(pixels, .62) >= 156 else 'adaptativo'
    confirmed = after_order(pixels, lines, True, contrast)
    return confirmed, factor, candidates


def rerender(pixels, candidates):
    paper = paper_rectify(pixels)
    if paper is not None:
        return paper
    core = candidates[candidates[:, 4] >= .52]
    return rectify(pixels, core)


def choose_alternative(base, alt, scheme):
    if alt is None or not scheme:
        return base, False
    n, certainty = geometry_quality(base[0])
    m, restored = geometry_quality(alt[0])
    good_length = m >= max(7, .76 * n) and (n < 28 or m <= 1.37 * n)
    if good_length and restored >= max(4, scheme * certainty):
        return alt, True
    return base, False


def select_image(pixels, rule):
    prepared, periodic = images(pixels)
    return prepared[rule['restauracion']], periodic


def read_models(models, pixels, rule, individual=False, local_models=None):
    transformed, periodic = select_image(pixels, rule)
    by_model = raw_scales(models, transformed, individual=individual)
    decoded = {name: basic(transformed, predictions, rule) for name, predictions in by_model.items()}
    alternate = {}
    if rule['enderezar']:
        plan = rerender(transformed, decoded['conjunto'][2])
        if plan is not None:
            straighten, inverse = plan
            by_view = raw_scales(models, straighten, individual=individual)
            for name, predictions in by_view.items():
                lines, factor, _ = basic(straighten, predictions, rule)
                alternate[name] = (source_coordinates(lines, inverse), factor)
    output = {}
    for name, package in decoded.items():
        (lines, factor), used = choose_alternative(package[:2], alternate.get(name), rule['enderezar'])
        if local_models and rule.get('verificador'):
            lines = revised(lines, logits(local_models[name], transformed, lines), rule['verificador'])
        output[name] = result(lines, factor) | {'rectificada': used, 'interferencia': periodic}
    return output


if __name__ == '__main__':
    from foto_robusta import CORRECTIONS, read_double

    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('foto', type=Path)
    parser.add_argument('--perfil', choices=('general', 'doble-cara'), default='general')
    parser.add_argument('--condicion', choices=tuple(CORRECTIONS), help='Corrección explícita del perfil de doble cara.')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if args.condicion and args.perfil != 'doble-cara':
        parser.error('--condicion requiere --perfil doble-cara')
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    with Image.open(args.foto) as image:
        gray = ImageOps.exif_transpose(image).convert('L')
        gray.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray)
    if args.perfil == 'doble-cara':
        folder = root / 'doble_cara'
        net = torch.jit.load(str(folder / 'modelo.pt'), map_location='cpu').eval()
        old = json.loads((folder / 'configuracion.json').read_text(encoding='utf-8'))
        rule = old['lectura'] | {'polaridad': old['polaridad_experimental']}
        method = None
        if args.condicion:
            optical = json.loads((folder / 'correcciones.json').read_text(encoding='utf-8'))
            method = optical['metodos'][args.condicion]
        reading = read_double(net, pixels, rule, method)
    else:
        model = torch.jit.load(str(root / 'modelo_robusto.pt'), map_location='cpu').eval()
        settings = json.loads((root / 'configuracion_robusta.json').read_text(encoding='utf-8'))
        local = None
        if settings['lectura'].get('verificador'):
            local = {'conjunto': torch.jit.load(str(root / 'verificador.pt'), map_location='cpu').eval()}
        reading = read_models({'ensamble': model}, pixels, settings['lectura'], local_models=local)['conjunto']
    if args.json:
        args.json.write_text(json.dumps(reading, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    else:
        print(reading['texto_braille'])
