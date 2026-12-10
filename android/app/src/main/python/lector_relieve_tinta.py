"""Conserva el descarte de tinta salvo evidencia independiente de celdas en relieve."""
import numpy as np
import tensores_ocr as torch

from contraste_claridad import weak_light
from lector_centros import decode
from lector_claridad import checked,inspect_scene,make_reading
from lector_meta5 import result
from lector_relectura import analyze
from lector_robusto import read_models
from lector_zoom import recognize as read_zoom
from rasgos_relieve import evidence,score,without_ink
from red_centros import Detector


def locators(path,seeds):
    readers = []
    for seed in seeds:
        m = Detector().to(memory_format=torch.channels_last).eval()
        m.load_state_dict(torch.load(path/f'mosaico_{seed}.pt',weights_only=True,map_location='cpu'))
        readers.append(m)
    return {f'semilla_{seed}':m for seed,m in zip(seeds,readers,strict=True)}


def checked_geometry(engine,actual,lines,zoom_factor,route):
    if not lines:
        return None
    view = make_reading(result(lines,zoom_factor),actual,[engine[1]])
    kept = checked(view,route,engine[3]['seleccion'])
    return kept | {'ruta_relieve':route} if kept['celdas'] else None


def read_masked(engine,zoom,original,cleaned,raster,route,scene):
    geometry = read_models({'base':engine[0]},raster,engine[2])['conjunto']
    found = checked_geometry(engine,cleaned,geometry['renglones'],geometry['zoom'],route)
    if not found:
        return None
    enclosing = {'original':found,'escena':scene,'candidatas':{'base':found['renglones']}}
    rule = {'pantalla':['base','estricto'],'luz_debil':['base','equilibrado'],'trama':.50,'tono':255}
    zoomed = read_zoom(engine,zoom,original,enclosing,rule)['zoom_celda']
    return zoomed | {'ruta_relieve':route}


def check_views(optical,zoom,evidence_nets,engine,pixels,prior,extra):
    old = prior['anterior']
    clean,scene = inspect_scene(pixels)
    options = {}
    if old['celdas']:
        rasgos,stats = evidence(evidence_nets,engine,pixels,old,clean,old['prueba_presencia'])
        options['zoom_anterior'] = {'lectura':old,'rasgos':rasgos,'prueba':stats}
    if not extra:
        return options
    genuine = without_ink(pixels) if old.get('motivo_rechazo') == 'tinta' else pixels
    if old.get('motivo_rechazo') == 'tinta':
        specialized = read_masked(engine,zoom,pixels,clean,genuine,'separa_tinta',scene)
    else:
        specialized = read_masked(engine,zoom,pixels,clean,weak_light(clean),'realce',scene)
    if specialized:
        features,stats = evidence(evidence_nets,engine,pixels,specialized,clean,specialized['prueba_presencia'])
        options[specialized['ruta_relieve']] = {'lectura':specialized,'rasgos':features,'prueba':stats}
    plausible,_ = analyze(optical,zoom,genuine,individual=False)
    encoded = plausible['relectura']
    for route,decode_mode in (('mosaico','conservador'),('reticula','guiado_conservador')):
        candidate = checked_geometry(engine,clean,decode(encoded,decode_mode),max(.70,old['zoom']),route)
        if candidate:
            features,stats = evidence(evidence_nets,engine,pixels,candidate,clean,candidate['prueba_presencia'])
            options[route] = {'lectura':candidate,'rasgos':features,'prueba':stats}
    return options


def needs(prior,rule):
    old,scene = prior['anterior'],prior['escena']
    if old.get('motivo_rechazo') == 'tinta':
        return 'tinta_mixta'
    if scene['trama'] >= rule['trama']:
        return 'pantalla'
    if scene['tono'] <= rule['tono']:
        return 'luz_debil'
    return None


def rerun(prior,rule):
    old = prior['anterior']
    kind = needs(prior,rule)
    if kind == 'tinta_mixta':
        return True
    if kind == 'pantalla':
        return (old['celdas'] >= 240 or (old['celdas'] >= 40 and old['prueba_presencia']['alineacion_vecinos'] < .80))
    return kind == 'luz_debil' and (old['celdas'] < rule['escasa'] or old['prueba_presencia']['filas_consistentes'] < .60)


def choose(prior,options,coefs,rule,seed=None):
    old = prior['anterior'] | {'ruta_relieve':'zoom_anterior'}
    kind = needs(prior,rule)
    if kind is None or not options:
        return old
    ranked = {}
    for name,current in options.items():
        measures = current['rasgos']
        stored = current.get('probabilidad') if seed is None else None
        probability = stored if stored is not None else (score(measures[seed],coefs[seed]) if seed else
                       float(np.mean([score(measures[key],coefs[key]) for key in coefs])))
        ranked[name] = (probability,current['lectura'],current['prueba'])
    original_evidence = ranked.get('zoom_anterior',(0.,old,old['prueba_presencia']))
    alternatives = [(key,p,r,ev) for key,(p,r,ev) in ranked.items() if key != 'zoom_anterior'] if rerun(prior,rule) else []
    if kind == 'tinta_mixta':
        qualified = [(name,p,r,ev) for name,p,r,ev in alternatives if p >= rule['mixta'] and r['celdas'] >= 4 and
                     ev['media_fuerte'] >= .84 and (ev['filas_consistentes'] >= .49 or ev['alineacion_vecinos'] >= .83)]
        if qualified:
            name,p,r,ev = max(qualified,key=lambda t: t[1]+.12*t[3]['alineacion_vecinos']+.08*t[3]['filas_consistentes'])
            return r | {'ruta_relieve':name,'p_relieve':p,'revision_tinta':True}
        return old
    if kind == 'pantalla':
        p,_,ev = original_evidence
        if old['celdas'] and p < rule['rechazo'] and (ev['mediana'] < .90 or ev['alineacion_vecinos'] < .80):
            recovered = [(name,q,r,m) for name,q,r,m in alternatives if q >= .70 and m['alineacion_vecinos'] >= .79]
            if recovered:
                name,q,r,_ = max(recovered,key=lambda x:x[1]+.1*x[3]['alineacion_vecinos'])
                return r | {'ruta_relieve':name,'p_relieve':q}
            return result([],old['zoom']) | {'ruta_relieve':'trama_sin_confirmar','motivo_rechazo':'trama','rechazo':True,
                                            'prueba_presencia':old['prueba_presencia'],'p_relieve':p}
        if old['celdas'] > 240:
            recovered = [(name,q,r,m) for name,q,r,m in alternatives if q >= .67 and m['alineacion_vecinos'] >= .79 and
                         28 <= r['celdas'] <= .7*old['celdas']]
            if recovered:
                name,q,r,_ = max(recovered,key=lambda x:x[1]+.1*x[3]['alineacion_vecinos'])
                return r | {'ruta_relieve':name,'p_relieve':q}
        return old
    if rerun(prior,rule):
        qualified = [(name,p,r,ev) for name,p,r,ev in alternatives if p >= rule['rescate'] and
                     r['celdas'] >= max(10,old['celdas']*1.20+6) and ev['filas_consistentes'] >= .70 and
                     ev['alineacion_vecinos'] >= .78 and ev['media_fuerte'] >= .87]
        if qualified:
            name,p,r,_ = max(qualified,key=lambda y:y[1]+.16*y[3]['alineacion_vecinos']+.06*np.log1p(y[2]['celdas']))
            return r | {'ruta_relieve':name,'p_relieve':p}
    return old


def recognize(optical,zoom,local,engine,pixels,prior,coefs,rule):
    options = {} if needs(prior,rule) is None else check_views(optical,zoom,local,engine,pixels,prior,rerun(prior,rule))
    single = {s:choose(prior,options,coefs,rule,s) for s in coefs}
    return {'relieve':choose(prior,options,coefs,rule),**single}
