"""Lector de escritorio con revisión de seis puntos por celda."""
from argparse import ArgumentParser
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch

from ejecutar_relieve_tinta import open_portable
from lector_claridad import inspect_scene
from lector_seis import alternatives, choose, scene_mode
from motor_centros import load_zoom
from releer_recortes import CROP_ROUTES, zoom_alternatives


def read(directory, pixels, options):
    before = open_portable(directory,pixels,options)
    if options.perfil=='doble-cara' or not before['celdas'] or before.get('revision_tinta') or before.get('motivo_rechazo') in ('tinta','trama'):
        return before
    spec=json.loads((directory/'politica.json').read_text(encoding='utf-8'))
    clean,scene=inspect_scene(pixels)
    rule=spec['regla']
    route=rule[scene_mode(scene,rule)]
    if route=='vigente':
        return before
    cropped=route in CROP_ROUTES
    label='recorte' if cropped else 'seis'
    models={f'semilla_{seed}':torch.jit.load(str(directory/f'{label}_{seed}.pt'),map_location='cpu').eval()
            for seed in spec['semillas']}
    if cropped:
        observations=zoom_alternatives(models,pixels,clean,before,False)
    else:
        _,zoom,_=load_zoom(directory)
        observations,_=alternatives(models,zoom,pixels,before['zoom'],False)
    return choose(before,observations['conjunto'],scene,rule)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('imagen',type=Path)
    cli.add_argument('--perfil',choices=('general','doble-cara'),default='general')
    cli.add_argument('--condicion',choices=('pantalla','luz_debil','oblicua','desenfoque'))
    cli.add_argument('--json',type=Path)
    args=cli.parse_args()
    if args.condicion and args.perfil!='doble-cara':
        cli.error('--condicion requiere --perfil doble-cara')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with Image.open(args.imagen) as image:
        gray=ImageOps.exif_transpose(image).convert('L')
        gray.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        pixels=np.asarray(gray)
    reading=read(Path(__file__).resolve().parent,pixels,args)
    if args.json:
        args.json.write_text(json.dumps(reading,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else:
        print(reading['texto_braille'])
