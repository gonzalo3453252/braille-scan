"""Combina seis puntos aprendidos, contorno y el lector con zoom ya validado."""
import cv2
import numpy as np
from scipy.spatial import cKDTree
import tensores_ocr as torch

from lector_centros import BITS, guided, magnify, merge
from lector_claridad import inspect_scene
from lector_meta5 import result
from lector_relectura import TILE, tiles
from red_centros import REG_SCALE, STRIDE, features
from red_seis import SixPoints
from reticula import align


ROUTES = ('seis', 'zoom_local', 'reticula', 'reticula_zoom')


def load_dense(path, seeds, step):
    models = {}
    for seed in seeds:
        network = SixPoints().to(memory_format=torch.channels_last).eval()
        network.load_state_dict(torch.load(path/f'seis_{seed}_{step}.pt',map_location='cpu',weights_only=True))
        models[f'semilla_{seed}'] = network
    return models


def observations(field, origin, farther, shape, ratio):
    score = 1 / (1 + np.exp(-np.clip(field[0], -20, 20)))
    maxima = cv2.dilate(score, np.ones((5,5),np.uint8))
    y, x = np.where((score == maxima) & (score >= .20))
    xy = np.c_[x,y].astype(np.float32) * STRIDE
    quad = xy[:,None] + REG_SCALE * field[1:9,y,x].T.reshape(-1,4,2)
    centers = quad.mean(axis=1)
    width,height = (np.ptp(quad,axis=1)/ratio).T
    delta = np.asarray(origin,np.float32)
    lower = np.where(delta > 0, 30, 1)
    upper = np.where(farther,TILE-29,np.asarray(shape[::-1])-delta-2)
    good = (np.all((centers >= lower) & (centers < upper),axis=1) & (width >= 6) & (height >= 9) &
            (width <= 100) & (height <= 130) & (width >= .28*height) & (width <= 1.63*height))
    return (quad[good]+delta) / ratio, score[y,x][good], field[9:,y,x].T[good]


def merge_readings(collection):
    geometry, strength = merge([(quads,p) for quads,p,_ in collection])
    if not len(strength):
        return geometry.reshape(0,4,2), strength, np.empty((0,6),np.float32)
    nearby = np.concatenate([q.mean(axis=1) for q,_,_ in collection])
    logits = np.concatenate([l for _,_,l in collection])
    weights = np.concatenate([p for _,p,_ in collection])
    size = np.maximum([7.,11.],np.median(np.ptp(geometry,axis=1),axis=0))
    an = geometry.mean(axis=1)/size
    tree = cKDTree(nearby/size)
    groups = tree.query_ball_point(an,.37)
    probabilities = []
    for center, group in zip(an,groups,strict=True):
        if not group:
            group = [tree.query(center,k=1)[1]]
        probabilities.append(np.average(logits[group],axis=0,weights=weights[group]**2))
    return geometry,strength,np.asarray(probabilities)


@torch.inference_mode()
def dense_observations(networks, cleaned, individual=True):
    collected = {'conjunto':[]} | ({name:[] for name in networks} if individual else {})
    for ratio in (.91, 1.18):
        resized = cv2.resize(cleaned,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_CUBIC)
        pack = list(tiles(resized))
        by_scale = {name:[] for name in collected}
        for offset in range(0,len(pack),3):
            slab = pack[offset:offset+3]
            batch = torch.from_numpy(np.stack([features(tile) for _,tile,_ in slab])).contiguous(memory_format=torch.channels_last)
            estimates = {name:module(batch).cpu() for name,module in networks.items()}
            mean = torch.stack(tuple(estimates.values())).mean(dim=0)
            for name, tensor in {'conjunto':mean,**(estimates if individual else {})}.items():
                for field,(origin,_,farther) in zip(tensor.numpy(),slab,strict=True):
                    by_scale[name].append(observations(field,origin,farther,resized.shape,ratio))
        for name in collected:
            collected[name].append(tuple(np.concatenate(block) for block in zip(*by_scale[name],strict=True)))
    return {name:merge_readings(items) for name,items in collected.items()}


def decode_cells(geometry, scores, bits, crops, method):
    if not len(scores):
        return [], 0.
    logit = bits @ ((BITS+1)*.5).T - np.logaddexp(0,bits).sum(axis=1,keepdims=True)
    if method.endswith('zoom') or method == 'zoom_local':
        logit = .72*logit + .28*np.log(np.maximum(crops,1.e-5))
    patterns = np.argmax(logit[:,1:],axis=1)+1
    probs = np.exp(logit - np.logaddexp.reduce(logit,axis=1,keepdims=True))
    certainty = probs[np.arange(len(patterns)),patterns]
    used = (scores >= .34) & ((certainty >= .31) | ((scores >= .62) & (certainty >= .19)))
    used &= probs[:,0] <= .40
    boxes = np.c_[geometry.min(axis=1), geometry.max(axis=1)]
    mass = np.sqrt(scores*np.maximum(.12,certainty))
    prepared = np.c_[boxes[used],mass[used],BITS[patterns[used]]]
    if not len(prepared):
        return [], 0.
    if method.startswith('reticula'):
        lines = guided(prepared,scores[used])
    else:
        lines,_ = align(prepared,.15,'vertical')
    if len(lines) >= 4:
        lines = [line for line in lines if len(line) >= 3 or max(c['confianza'] for c in line) >= .63]
    return lines, float(np.median(mass[used]))


def alternatives(models, zoom, pixels, size_hint, individual=True):
    cleaned, scene = inspect_scene(pixels)
    views = dense_observations(models,cleaned,individual)
    candidates = {}
    for key,(geometry,scores,bits) in views.items():
        crops = magnify(zoom,pixels,cleaned,geometry)
        group = {}
        for method in ROUTES:
            lines,mass = decode_cells(geometry,scores,bits,crops,method)
            group[method] = result(lines,size_hint) | {'ruta_seis':method,'confianza_seis':mass}
        candidates[key] = group
    return candidates, scene


def choose(prior, options, scene, rule):
    if not prior['celdas'] or prior.get('revision_tinta') or prior.get('motivo_rechazo') in ('tinta','trama'):
        return prior
    mode = scene_mode(scene,rule)
    route = rule.get(mode, 'vigente')
    if route == 'vigente':
        return prior
    reading = options[route]
    old_count,new_count = prior['celdas'],reading['celdas']
    if new_count < max(5,.48*old_count-5) or new_count > max(28,rule['crecimiento']*old_count+12):
        return prior
    if reading['confianza_seis'] < rule['confianza']:
        return prior
    return reading | {'rechazo':False}


def scene_mode(scene,rule):
    if scene['trama'] >= rule['trama']:
        return 'pantalla'
    if scene['tono'] <= rule['tono']:
        return 'luz_debil'
    return 'difusa'
