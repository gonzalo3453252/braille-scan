"""Lector de escritorio con comprobación adicional de relieve."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageOps
import tensores_ocr as torch

from lector_claridad import read_from_archive
from lector_relieve_tinta import recognize
from motor_centros import load_zoom,previous


def open_portable(directory,pixels,options):
    if options.perfil == 'doble-cara':
        return read_from_archive(directory,pixels,options)
    spec = json.loads((directory/'regla_relieve.json').read_text(encoding='utf-8'))
    frozen,zoom,tuning = load_zoom(directory)
    initial = previous(frozen,zoom,tuning,pixels)
    network = {name:{f'semilla_{s}':torch.jit.load(str(directory/f'{name}_{s}.pt'),map_location='cpu').eval()
                     for s in spec['semillas']} for name in ('local','optica')}
    return recognize(network['optica'],zoom,network['local'],frozen,pixels,initial,spec['modelos'],spec['regla'])['relieve']


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('imagen',type=Path)
    cli.add_argument('--perfil',choices=('general','doble-cara'),default='general')
    cli.add_argument('--condicion',choices=('pantalla','luz_debil','oblicua','desenfoque'))
    cli.add_argument('--json',type=Path)
    args = cli.parse_args()
    if args.condicion and args.perfil != 'doble-cara':
        cli.error('--condicion requiere --perfil doble-cara')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with Image.open(args.imagen) as im:
        photo = ImageOps.exif_transpose(im).convert('L')
        photo.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        pixels = np.asarray(photo)
    reading = open_portable(Path(__file__).resolve().parent,pixels,args)
    if args.json:
        args.json.write_text(json.dumps(reading,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else:
        print(reading['texto_braille'])
