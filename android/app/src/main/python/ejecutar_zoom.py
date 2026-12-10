"""Ejecuta el OCR de escritorio de Braille Scan."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch

from lector_claridad import read_from_archive
from lector_zoom import fixed_models, prepare, recognize


def read_page(directory, pixels, options):
    if options.perfil == 'doble-cara':
        return read_from_archive(directory, pixels, options)
    specification = json.loads((directory / 'regla_zoom.json').read_text(encoding='utf-8'))
    if not specification['activo']:
        return read_from_archive(directory, pixels, options)
    engine = fixed_models(directory)
    nets = {f'semilla_{seed}': torch.jit.load(str(directory / f'celda_semilla_{seed}.pt'), map_location='cpu').eval()
            for seed in specification['semillas']}
    if len(nets) != 3:
        raise RuntimeError('El perfil general requiere los tres lectores de celda del paquete.')
    return recognize(engine, nets, pixels, prepare(engine, pixels), specification['regla'])['zoom_celda']


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('foto', type=Path)
    parser.add_argument('--perfil', choices=('general', 'doble-cara'), default='general')
    parser.add_argument('--condicion', choices=('pantalla', 'luz_debil', 'oblicua', 'desenfoque'))
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if args.condicion and args.perfil != 'doble-cara':
        parser.error('--condicion necesita --perfil doble-cara')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with Image.open(args.foto) as opened:
        image = ImageOps.exif_transpose(opened).convert('L')
        image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        pixels = np.asarray(image)
    reading = read_page(Path(__file__).resolve().parent, pixels, args)
    if args.json:
        args.json.write_text(json.dumps(reading, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    else:
        print(reading['texto_braille'])
