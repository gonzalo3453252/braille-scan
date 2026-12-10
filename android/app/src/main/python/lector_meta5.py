"""Lector de seis puntos con zoom y alineación de renglones adaptativos."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch

from entrada import channels
from filtro_reverso import filter_lines, relative, relief_strength
from lector_doble_cara import cells_in_order, scale_quality, zoom_cells
from lector_relieve import decode_cells
from perfiles_opticos import alternatives, choose, source_coordinates
from polaridad import optics, screen
from reticula import align, support


SCALES = (.39, .48, .58, .69, .81, .95, 1.10, 1.29)


@torch.inference_mode()
def raw_scales(models, pixels, individual=False, scales=SCALES):
    outputs = {name: {} for name in models} if individual else {}
    outputs['conjunto'] = {}
    for factor in scales:
        gray = cv2.resize(pixels, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC)
        image = torch.from_numpy(channels(gray)[None]).contiguous(memory_format=torch.channels_last)
        predictions = {name: model(image)[0] for name, model in models.items()}
        ensemble = torch.stack(list(predictions.values())).mean(dim=0)
        sets = (predictions if individual else {}) | {'conjunto': ensemble}
        for key, logits in sets.items():
            found = decode_cells(logits, .16)
            found[:, :4] /= factor
            outputs[key][factor] = found
    return outputs


def choose_zoom(predictions, kind):
    if kind == 'filas':
        return max(predictions, key=lambda z: support(predictions[z]))
    return max(predictions, key=lambda z: scale_quality(predictions[z], kind))


def ordered(cells, shape, floor, geometry):
    if geometry == 'previa':
        return cells_in_order(cells, shape, floor), None
    return align(cells, floor, geometry)


def after_order(pixels, lines, shorts, contrast):
    if shorts and len(lines) >= 6:
        lines = [row for row in lines if len(row) > 2 or max(c['confianza'] for c in row) >= .67]
    if contrast == 'experimental':
        lines = filter_lines(lines, relative(*relief_strength(pixels, lines, 'puntos'), False), .52)
    elif contrast in ('adaptativo', 'mixto') and sum(map(len, lines)) >= 20:
        xy, strength = relief_strength(pixels, lines, 'puntos')
        ratios = relative(xy, strength, False)
        weak = (ratios >= .22) & (ratios < .51)
        strong = ratios > .69
        dramatic = weak.mean() > .10 and strong.mean() >= .44 and ((ratios >= .51) & (ratios < .69)).mean() < .18
        if dramatic:
            lines = filter_lines(lines, ratios, .47 if contrast == 'adaptativo' else .52)
        elif contrast == 'mixto':
            local = relative(xy, strength, True)
            lines = filter_lines(lines, np.maximum(local, ratios), .29)
    if shorts and len(lines) <= 3 and sum(map(len, lines)) < 6:
        has_line = any(len(row) >= 3 and np.mean([c['confianza'] for c in row]) >= .66 for row in lines)
        exceptionally_clear = any(c['confianza'] >= .91 for row in lines for c in row)
        if not has_line and not exceptionally_clear:
            return []
    return lines


def read_predictions(pixels, predictions, config):
    factor = choose_zoom(predictions, config['zoom'])
    cells = zoom_cells(predictions, factor, config['fusion'])
    lines, _ = ordered(cells, pixels.shape, config['umbral'], config['geometria'])
    return after_order(pixels, lines, config['filas_pequenas'], config['contraste']), factor


def rescue(models, pixels, predictions, config, individual=False):
    factor = choose_zoom(predictions, config['zoom'])
    cells = zoom_cells(predictions, factor, config['fusion'])
    result = {name: {} for name in models} if individual else {}
    result['conjunto'] = {}
    for key, image, inverse in alternatives(pixels, cells):
        limit = .36 if key in ('trama', 'trama_local', 'relieve') else .43
        params = config | {'umbral': min(limit, config['umbral']), 'contraste': 'adaptativo'}
        scales = tuple(s for s in SCALES if .60 * factor <= s <= 1.61 * factor)
        for name, source in raw_scales(models, image, individual=individual, scales=scales).items():
            lines, zoom = read_predictions(image, source, params)
            result[name][key] = (lines if inverse is None else source_coordinates(lines, inverse), zoom)
    return result if individual else result['conjunto']


def result(lines, factor):
    return {'texto_braille': '\n'.join(''.join(chr(0x2800 + c['patron']) for c in row) for row in lines),
            'celdas': sum(map(len, lines)), 'renglones': lines, 'zoom': factor}


def recognize(model, pixels, config):
    readers = {'exportado': model}
    candidates = raw_scales(readers, pixels)['conjunto']
    original = read_predictions(pixels, candidates, config)
    rule = config.get('rescates')
    name, (lines, factor) = choose(original, rescue(readers, pixels, candidates, config) if rule else {}, rule)
    polar = config.get('polaridad')
    if polar:
        lines = screen(lines, optics(pixels, lines), polar)
    return result(lines, factor) | {'ruta': name}


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('foto', type=Path)
    parser.add_argument('--modelo', type=Path, default=root / 'modelo.pt')
    parser.add_argument('--configuracion', type=Path, default=root / 'configuracion.json')
    parser.add_argument('--json', type=Path)
    parser.add_argument('--polaridad-reverso', action='store_true', help='Aplica el filtro experimental de luces y sombras.')
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    net = torch.jit.load(str(args.modelo), map_location='cpu').eval()
    document = json.loads(args.configuracion.read_text(encoding='utf-8'))
    settings = document['lectura']
    if args.polaridad_reverso:
        rule = document.get('polaridad_experimental')
        if rule is None:
            parser.error('El filtro experimental necesita la configuración del perfil de fotos reales.')
        settings = settings | {'polaridad': rule}
    with Image.open(args.foto) as photo:
        image = ImageOps.exif_transpose(photo).convert('L')
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        reading = recognize(net, np.asarray(image), settings)
    if args.json:
        args.json.write_text(json.dumps(reading, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    else:
        print(reading['texto_braille'])
