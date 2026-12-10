"""Lector de escritorio con recuperación de celdas por coincidencia geométrica."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch

from ejecutar_fotos import Reader
from ejecutar_seis import read as optical_read
from fusion_celdas import decode, optical_agreement, page_features, prepare, probabilities
from lector_fotos import SEEDS
from lectura_paralela import overlap
from refuerzo_foto import reinforced_view
from revisar_fusion import revise, zoom_evidence


def route(rules,pixels,photo,double,reinforced):
    p = rules['selector']
    x = page_features(pixels,photo,double,reinforced,p['anterior'])
    belief = float(probabilities(x,p['modelo']))
    return ('foto' if belief>=p['umbral'] else 'simulada'),belief


def choose(variant,policy,photo,double,reinforced,raw):
    config = policy[variant]
    if config['opciones'] == 'original' or (variant=='simulada' and photo.get('motivo_rechazo') in ('tinta','trama')):
        return photo
    prepared = prepare(photo,double,reinforced,raw)
    likelihood = probabilities(prepared[3],config['clasificacion'])
    return decode(prepared,likelihood,config['opciones'],photo.get('zoom') or 1.)


def optical_backed(rule, optical, photo, double, reinforced):
    minimum=rule.get('respaldo_optico_minimo')
    if minimum is None:
        return True
    return optical_agreement(optical,(photo,double,reinforced))>=minimum


def revisitors(folder,rule):
    if 'recorte_ambiguo' not in rule:
        return None
    return {str(seed):torch.jit.load(str(folder/f'zoom_foto_{seed}.pt'),map_location='cpu').eval() for seed in SEEDS}


def finalize_photo(reading,pixels,rule,models,seed='conjunto'):
    if models is None:
        return reading
    classifier=models if seed=='conjunto' else {seed:models[seed]}
    return revise(reading,zoom_evidence(classifier,pixels,reading),rule['recorte_ambiguo'])


class RecoveryReader:
    def __init__(self, folder, previous=None):
        self.folder = Path(folder)
        self.previous = Path(previous) if previous else self.folder
        self.reader = Reader(self.folder,self.previous)
        self.rule = json.loads((self.folder/'regla_fusion.json').read_text(encoding='utf-8'))
        self.models = None
        self.revision_models = None

    def photo_result(self,fused,pixels,belief):
        if self.revision_models is None:
            self.revision_models = revisitors(self.folder,self.rule)
        scored=finalize_photo(fused,pixels,self.rule,self.revision_models)
        return scored | {'probabilidad_ruta_foto':belief}

    def read(self,pixels,options,review=None):
        if options.perfil=='doble-cara':
            return optical_read(self.previous,pixels,options)
        maps_by_seed, double = overlap(
            lambda: self.reader.proposals(pixels),
            lambda: optical_read(self.previous,pixels,SimpleNamespace(perfil='doble-cara',condicion=None)),
        )
        maps = maps_by_seed['conjunto']
        photo = self.reader.new_reading(maps,pixels)
        enhanced = {'renglones':[]}
        if self.rule['usar_refuerzo']:
            if self.models is None:
                self.models = {str(s):torch.jit.load(str(self.folder/f'recuperacion_{s}.pt'),map_location='cpu').eval() for s in SEEDS}
            enhanced = reinforced_view(self.models,pixels,photo,self.reader.options(),False)['conjunto']
        selection, belief = route(self.rule,pixels,photo,double,enhanced)
        fused = choose('foto',self.rule,photo,double,enhanced,maps)
        permits = self.reader.permits(pixels,fused)
        original=None
        if selection == 'foto' and permits:
            output=self.photo_result(fused,pixels,belief)
        else:
            original=optical_read(self.previous,pixels,options)
            if permits and not optical_backed(self.rule,original,photo,double,enhanced):
                output=self.photo_result(fused,pixels,belief)
            else:
                output=choose('simulada',self.rule,original,double,enhanced,maps) | {'probabilidad_ruta_foto':belief}
        if review and output['celdas']>=6 and output.get('motivo_rechazo') not in ('tinta','trama'):
            if original is None:
                original=optical_read(self.previous,pixels,options)
            return review(output,(original,double,photo))
        return output


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('imagen',type=Path)
    p.add_argument('--perfil',choices=('general','doble-cara'),default='general')
    p.add_argument('--condicion',choices=('pantalla','luz_debil','oblicua','desenfoque'))
    p.add_argument('--json',type=Path)
    args=p.parse_args()
    if args.condicion and args.perfil!='doble-cara':
        p.error('--condicion requiere --perfil doble-cara')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with Image.open(args.imagen) as image:
        gray=ImageOps.exif_transpose(image).convert('L')
        gray.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        pixels=np.asarray(gray)
    result=RecoveryReader(Path(__file__).resolve().parent).read(pixels,args)
    if args.json:
        args.json.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else:
        print(result['texto_braille'])
