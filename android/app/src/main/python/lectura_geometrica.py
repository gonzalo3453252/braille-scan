"""Aplica la geometría sobre las observaciones compartidas de las tres semillas."""
import numpy as np

from cotejo_multivista import prepare,refine
from deteccion_contraste_local import local_view
from geometria_renglones import emit,prepare_layout
from lector_fotos import SEEDS
from lectura_paralela import overlap
from relectura_estructurada import prepare_photo,reconstruction
from v5_visual import VisualV5


def read_layout(reader,pixels,native,options,policy,usable_anchor):
    profile=options.perfil
    selected=reader.rule['perfiles'][profile]
    polar=reader.optics if selected['polaridad'] else None
    main=reader.multiview['semilla_general'] if profile=='general' else 'conjunto'
    prior=reader.previous
    previous={}
    frames={}

    def optical_views():
        if reader.v5 is None:
            reader.v5=VisualV5(reader.folder/'braillescan_v5.onnx')
        original=reader.v5.cells(pixels)
        return (original,*reader.v5.alternate_views(pixels,native))

    observations,variants=overlap(lambda:reader.observations(pixels,True),optical_views)
    all_maps,camera,duplex,reinforcement=observations
    original=variants[0]
    for key in ('conjunto',*map(str,SEEDS)):
        proposals=all_maps[key]
        photo=camera if key=='conjunto' else prior.reader.new_reading(proposals,pixels,key)
        views=(proposals,photo,duplex,reinforcement[key],[])
        anchor=reader.base(pixels,options,selected['ancla'],views,key)
        if not usable_anchor(pixels,anchor,profile,prior.reader):
            if key==main:
                return prior.read(pixels,options)
            continue
        if prior.revision_models is None:
            prior.photo_result(anchor,pixels,1.)
        zoom=prior.revision_models if key=='conjunto' else {key:prior.revision_models[key]}
        stage=prepare_photo(pixels,anchor,views[1:4],original,zoom,native if selected['nativo'] else None)
        previous[key]=reconstruction(stage,selected,pixels,polar)
        frames[key]=prepare(pixels,native,previous[key],views[1:4],variants,zoom)
    established=refine(frames[main],reader.multiview['perfiles'][profile],previous[main],pixels,polar)
    optical=local_view(reader.v5,pixels,native,camera) if policy['contraste'] else np.empty((0,68),np.float32)
    layout=prepare_layout(established,list(frames.values()),optical,list(previous.values())) if frames[main] is not None else None
    output=emit(layout,policy,established,pixels,polar)
    before_recovery=output
    if reader.rescue and (recovery:=reader.rescue['perfiles'][profile]):
        from rescate_local import prepare_rescue,recover

        candidates=prepare_rescue(output,layout,pixels,native,prior.revision_models,recovery['rejilla'])
        output=recover(output,candidates,recovery,pixels,polar)
    established_layout=output.get('ruta_seis') in ('rescate_local','geometria_renglones')
    if established_layout and reader.regional and (regional:=reader.regional['perfiles'][profile]):
        from deteccion_regional import regional_views
        from rescate_local import recover
        from revision_regional import evidence

        views=regional_views(pixels,camera,prior.reader.models)
        proposals=evidence(output,views,'conjunto',pixels,native,prior.revision_models)
        side=reader.optics if regional.get('filtrar_reverso') else polar
        output=recover(output,proposals,regional,pixels,side)
    correction=reader.cell_review['perfiles'].get(profile) if reader.cell_review else None
    if correction and established_layout and output['celdas']>=6:
        from fusion_celdas import cell_array
        from presencia_fisica import apply_kept,close_pairs,keep_pairs
        from verificar_celdas import evidence,recrops,review

        views=tuple(map(cell_array,(camera,duplex,reinforcement['conjunto'])))
        observed=evidence(output,before_recovery,views,*recrops(output,pixels,native,prior.revision_models),'conjunto')
        revised=review(output,observed,correction['patrones'])
        removal=correction['superpuestas']
        if removal and revised['celdas']==output['celdas']:
            kept=keep_pairs(observed,close_pairs(output,observed),removal)
            revised=apply_kept(revised,kept)
        output=revised
    grid=reader.grid_review['perfiles'].get(profile) if reader.grid_review else None
    if grid and established_layout and output['celdas']>=10:
        from deteccion_por_franjas import views as native_views
        from fusion_celdas import cell_array
        from rescate_reticula import detector_arrays,evidence,review,with_bits

        detector=native_views(pixels,native,camera,prior.reader.models)
        optical=[with_bits(cell_array(value)) for value in (camera,duplex,reinforcement['conjunto'])]
        proposals=evidence(output,pixels,native,detector_arrays(detector,'conjunto')+optical,prior.revision_models)
        output=review(output,proposals,grid)
    return output
