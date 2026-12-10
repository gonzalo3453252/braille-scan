"""Lee una foto con el perfil general ajustado o con el perfil doble cara."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch

from ejecutar_seis import read as previous_read
from lector_fotos import SEEDS, detect, recover
from selector_foto import route_probability
from tipo_pagina import probability
from zoom_fotos import candidates as zoom_candidates


class Reader:
    def __init__(self, directory, previous_directory=None, rule_file='regla.json', use_selector=False):
        self.directory = Path(directory)
        self.previous = Path(previous_directory) if previous_directory is not None else self.directory
        self.rule_file = rule_file
        self.models = None
        self.zoom_models = None
        self.policy = None
        self.selector = json.loads((self.directory/'selector.json').read_text(encoding='utf-8')) if use_selector else None

    def options(self):
        if self.policy is None:
            self.policy = json.loads((self.directory/self.rule_file).read_text(encoding='utf-8'))['ajuste']
            settings = json.loads((self.previous/'configuracion_claridad.json').read_text(encoding='utf-8'))
            self.ink = settings.get('tinta')
        return self.policy

    def proposals(self, pixels, individual=False):
        if self.models is None:
            self.models = {str(seed): torch.jit.load(str(self.directory/f'foto_{seed}.pt'), map_location='cpu').eval() for seed in SEEDS}
        return detect(self.models, pixels, individual=individual)

    def new_reading(self, proposals, pixels=None, seed=None):
        policy = self.options()
        initial = recover(proposals, policy)
        method = policy.get('metodo_zoom')
        if method and initial['celdas']:
            if self.zoom_models is None:
                self.zoom_models = {str(s): torch.jit.load(str(self.directory/f'zoom_foto_{s}.pt'), map_location='cpu').eval() for s in SEEDS}
            pool = self.zoom_models if seed is None else {seed:self.zoom_models[seed]}
            initial = zoom_candidates(pool, pixels, initial, (method,))[method]
        return initial | {'ruta_seis': 'foto_ajustada'}

    def permits(self, pixels, candidate):
        self.options()
        if self.ink and probability(pixels, self.ink) >= self.ink['umbral']:
            return False
        lines = candidate['renglones']
        substantial = [cell for line in lines if len(line) >= 4 for cell in line]
        return len(substantial) >= max(8, .45*candidate['celdas']) and np.median([cell['confianza'] for cell in substantial]) >= .58

    def read(self, pixels, options):
        if options.perfil == 'doble-cara':
            return previous_read(self.previous, pixels, options)
        if self.selector and route_probability(pixels, self.selector) < self.selector['umbral']:
            return previous_read(self.previous, pixels, options)
        candidate = self.new_reading(self.proposals(pixels)['conjunto'], pixels)
        if self.permits(pixels, candidate):
            return candidate
        return previous_read(self.previous, pixels, options)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('imagen', type=Path)
    cli.add_argument('--perfil', choices=('general', 'doble-cara'), default='general')
    cli.add_argument('--condicion', choices=('pantalla', 'luz_debil', 'oblicua', 'desenfoque'))
    cli.add_argument('--json', type=Path)
    options = cli.parse_args()
    if options.condicion and options.perfil != 'doble-cara':
        cli.error('--condicion requiere --perfil doble-cara')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with Image.open(options.imagen) as source:
        gray = ImageOps.exif_transpose(source).convert('L')
        gray.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray)
    directory = Path(__file__).resolve().parent
    output = Reader(directory, use_selector=(directory/'selector.json').is_file()).read(pixels, options)
    if options.json:
        options.json.write_text(json.dumps(output, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    else:
        print(output['texto_braille'])
