"""Lector general y de doble cara con cotejo de patrones para fotos de papel."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import cv2
import numpy as np
from PIL import Image,ImageOps
import tensores_ocr as torch

from consenso_semillas import add_consensus,candidate_consensus
from ejecutar_recuperacion import RecoveryReader,choose,finalize_photo,optical_backed,optical_read,revisitors,route
from lector_fotos import SEEDS
from refuerzo_foto import reinforced_view
from relectura_estructurada import prepare_photo,reconstruction
from tipo_pagina import probability
from v5_visual import VisualV5
from visual_papel import native_gray,permits_revision,raster_color


def usable_anchor(pixels,anchor,profile,reader):
    if not anchor['celdas'] or anchor.get('motivo_rechazo') in ('tinta','trama'):
        return False
    if profile=='general':
        reader.options()
        ink=reader.ink
        return not ink or probability(pixels,ink)<ink['umbral']
    return True


class PatternReader:
    def __init__(self,folder):
        self.folder=Path(folder)
        self.previous=RecoveryReader(self.folder)
        self.rule=json.loads((self.folder/'regla_relectura.json').read_text(encoding='utf-8'))
        self.optics=json.loads((self.folder/'doble_cara/configuracion.json').read_text(encoding='utf-8'))['polaridad_experimental']
        multiview=self.folder/'regla_multivista.json'
        self.multiview=json.loads(multiview.read_text(encoding='utf-8')) if multiview.is_file() else None
        layout=self.folder/'regla_geometria.json'
        self.layout=json.loads(layout.read_text(encoding='utf-8')) if layout.is_file() else None
        rescue=self.folder/'regla_rescate_omisiones.json'
        self.rescue=json.loads(rescue.read_text(encoding='utf-8')) if rescue.is_file() else None
        regional=self.folder/'regla_revision_regional.json'
        self.regional=json.loads(regional.read_text(encoding='utf-8')) if regional.is_file() else None
        cell_review=self.folder/'regla_verificacion_celdas.json'
        self.cell_review=json.loads(cell_review.read_text(encoding='utf-8')) if cell_review.is_file() else None
        grid_review=self.folder/'regla_rescate_reticula.json'
        self.grid_review=json.loads(grid_review.read_text(encoding='utf-8')) if grid_review.is_file() else None
        self.optical_crops=None
        self.v5=None

    def observations(self,pixels,individual):
        former=self.previous
        all_maps=former.reader.proposals(pixels,individual=individual)
        pivot=former.reader.new_reading(all_maps['conjunto'],pixels)
        double=optical_read(self.folder,pixels,SimpleNamespace(perfil='doble-cara',condicion=None))
        if former.models is None:
            former.models={str(seed):torch.jit.load(str(self.folder/f'recuperacion_{seed}.pt'),map_location='cpu').eval() for seed in SEEDS}
        alternatives=reinforced_view(former.models,pixels,pivot,former.reader.options(),individual)
        return all_maps,pivot,double,alternatives

    def acquire(self,pixels,independent=False,selected='conjunto'):
        former=self.previous
        all_maps,pivot,double,alternatives=self.observations(pixels,independent or selected!='conjunto')
        maps=all_maps[selected]
        photo=pivot if selected=='conjunto' else former.reader.new_reading(maps,pixels,selected)
        enhanced=alternatives[selected]
        seeds=[]
        if independent:
            for seed in map(str,SEEDS):
                reading=former.reader.new_reading(all_maps[seed],pixels,seed)
                seeds.append(choose('foto',former.rule,reading,double,alternatives[seed],all_maps[seed]))
        return maps,photo,double,enhanced,seeds

    def base(self,pixels,options,anchor,views,seed):
        maps,photo,double,enhanced,_=views
        former=self.previous
        if anchor=='doble':
            return double
        chosen=choose('foto',former.rule,photo,double,enhanced,maps)
        if anchor=='fusion':
            if former.revision_models is None:
                former.revision_models=revisitors(self.folder,former.rule)
            return finalize_photo(chosen,pixels,former.rule,former.revision_models,seed)
        selection,belief=route(former.rule,pixels,photo,double,enhanced)
        eligible=bool(former.reader.permits(pixels,chosen))
        if eligible and selection=='foto':
            return former.photo_result(chosen,pixels,belief)
        original=optical_read(self.folder,pixels,options)
        if eligible and not optical_backed(former.rule,original,photo,double,enhanced):
            return former.photo_result(chosen,pixels,belief)
        return choose('simulada',former.rule,original,double,enhanced,maps)

    def read(self,pixels,options,color=None,native=None):
        selected=self.rule['perfiles'][options.perfil]
        layout=self.layout['perfiles'][options.perfil] if self.layout else None
        paper=self.rule['papel']
        if layout and layout.get('papel_extendido'):
            paper=paper|{'umbral':self.layout['papel_extendido']}
        if options.condicion or selected is None:
            return self.previous.read(pixels,options)
        if not permits_revision(color,paper):
            synthetic=self.cell_review.get('sinteticas') if self.cell_review and options.perfil=='general' else None
            restore=self.grid_review.get('sinteticas') if self.grid_review and options.perfil=='general' else None
            if synthetic or restore:
                from fusion_celdas import cell_array
                from verificar_celdas import evidence,recrops,review

                def review_optical(baseline,sources):
                    views=tuple(map(cell_array,sources))
                    if synthetic:
                        if self.previous.revision_models is None:
                            self.previous.revision_models=revisitors(self.folder,self.previous.rule)
                        patches=self.previous.revision_models
                        observed=evidence(baseline,baseline,views,*recrops(baseline,pixels,native,patches),'conjunto')
                        baseline=review(baseline,observed,synthetic)
                    if restore and baseline['celdas']>=10:
                        from rescate_reticula import evidence as gaps,review as fill,with_bits

                        if self.optical_crops is None:
                            self.optical_crops={str(seed):torch.jit.load(str(self.folder/f'recorte_{seed}.pt'),
                                                                         map_location='cpu').eval() for seed in SEEDS}
                        suggestions=gaps(baseline,pixels,native,[with_bits(a) for a in views],self.optical_crops)
                        baseline=fill(baseline,suggestions,restore)
                    return baseline

                return self.previous.read(pixels,options,review_optical)
            return self.previous.read(pixels,options)
        if layout:
            from lectura_geometrica import read_layout

            return read_layout(self,pixels,native,options,layout,usable_anchor)
        consensus=self.rule.get('consenso_general') if options.perfil=='general' else None
        seed=self.rule.get('semilla_general','conjunto') if options.perfil=='general' else 'conjunto'
        policy=self.multiview['perfiles'][options.perfil] if self.multiview else None
        if policy and options.perfil=='general':
            seed=self.multiview.get('semilla_general',seed)
        views=self.acquire(pixels,independent=bool(consensus),selected=seed)
        base=self.base(pixels,options,selected['ancla'],views,seed)
        if not usable_anchor(pixels,base,options.perfil,self.previous.reader):
            return self.previous.read(pixels,options)
        if self.previous.revision_models is None:
            self.previous.photo_result(base,pixels,1.)
        if self.v5 is None:
            self.v5=VisualV5(self.folder/'braillescan_v5.onnx')
        visual=self.v5.cells(pixels)
        zoom_models=self.previous.revision_models if seed=='conjunto' else {seed:self.previous.revision_models[seed]}
        stage=prepare_photo(pixels,base,views[1:4],visual,zoom_models,
                            native if selected['nativo'] else None)
        output=reconstruction(stage,selected,pixels,self.optics if selected['polaridad'] else None)
        if consensus:
            evidence=candidate_consensus(output,views[4],pixels,self.previous.revision_models,visual)
            output=add_consensus(output,evidence,consensus,selected['tolerancia'])
        if policy:
            from cotejo_multivista import prepare,refine

            crosscheck=(visual,*self.v5.alternate_views(pixels,native))
            checked=prepare(pixels,native,output,views[1:4],crosscheck,zoom_models)
            output=refine(checked,policy,output,pixels,self.optics if selected['polaridad'] else None)
        return output


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('foto',type=Path)
    p.add_argument('--perfil',choices=('general','doble-cara'),default='general')
    p.add_argument('--condicion',choices=('pantalla','luz_debil','oblicua','desenfoque'))
    p.add_argument('--json',type=Path)
    opts=p.parse_args()
    if opts.condicion and opts.perfil!='doble-cara':
        p.error('--condicion requiere --perfil doble-cara')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    with Image.open(opts.foto) as source:
        gray=ImageOps.exif_transpose(source).convert('L')
        gray.thumbnail((1280,1280),Image.Resampling.LANCZOS)
        low=np.asarray(gray)
        color=raster_color(source)
        native=native_gray(source)
    result=PatternReader(Path(__file__).resolve().parent).read(low,opts,color,native)
    if opts.json:
        opts.json.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    else:
        print(result['texto_braille'])
