"""Ajusta tres detectores de apoyo para recuperar celdas débiles en fotos y simulaciones."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from rutas import DEST, INITIAL, RESULTS, SEEDS, load, sha, write
from red_seis import SixPoints
from red_centros import STRIDE, features
from operaciones import SIZE, labels, objective


@lru_cache(maxsize=88)
def page(path, annotations):
    with Image.open(path) as source:
        image = source.convert('L')
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        pixels = np.asarray(image)
    marks = np.asarray(annotations, dtype=np.float32).reshape(-1,5)
    bounds = marks[:, :4]*np.tile(pixels.shape[::-1],2)
    corners = bounds[:,(0,1,2,1,2,3,0,3)].reshape(-1,4,2).astype(np.float32)
    patterns = marks[:,4].astype(int)
    return pixels,corners,((patterns[:,None]>>np.arange(6))&1).astype(np.float32)


def patch(row, rng):
    image, corners, patterns = page(row['archivo'], tuple(map(tuple,row['anotaciones'])))
    centers = corners.mean(axis=1)
    if len(corners):
        i = rng.integers(len(corners))
        width = corners[i,1,0]-corners[i,0,0]
        factor = np.clip(rng.uniform(11.5,21.) / max(2.,width),.13,3.2)
        location = centers[i]+rng.uniform(-.23,.23,2)*SIZE/factor
    else:
        factor = rng.uniform(.38,1.5)
        location = rng.uniform([0,0],image.shape[::-1])
    rotation = rng.uniform(-13.,13.)
    if rng.random()<.12:
        rotation += 180.
        patterns = patterns[:,[5,4,3,2,1,0]]
    affine = cv2.getRotationMatrix2D(tuple(location),float(rotation),float(factor)).astype(np.float32)
    affine[1,:2] *= rng.uniform(.87,1.13)
    mirror = rng.random()<.20
    if mirror:
        affine[0,:2] *= -1
        patterns = patterns[:,[3,4,5,0,1,2]]
    affine[:,2] = .5*SIZE-affine[:,:2]@location
    raster = cv2.warpAffine(image,affine,(SIZE,SIZE),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    if rng.random()<.75:
        raw = raster.astype(np.float32)
        base = cv2.GaussianBlur(raw,(0,0),7.)
        gain = rng.uniform(.72,1.28)
        texture = rng.uniform(.40,1.65)
        details = raw-base
        if rng.random()<.25:
            details = cv2.GaussianBlur(details,(0,0),rng.uniform(.45,.93))
        field = (base-135.)*gain+rng.uniform(93.,175.)+texture*details
        field += rng.normal(0.,rng.uniform(0.,1.5),raster.shape).astype(np.float32)
        raster = np.clip(field,0.,255.).astype(np.uint8)
    nearby = np.all(abs(centers-location)<.90*SIZE/factor,axis=1)
    moved = corners[nearby]@affine[:,:2].T+affine[:,2]
    # Reordena las esquinas cuando la orientación cambia, conservando las cajas del eje final.
    if rotation>90:
        moved = moved[:,[2,3,0,1]]
    if mirror:
        moved = moved[:,[1,0,3,2]]
    lattice = np.rint(moved.mean(axis=1)/STRIDE).astype(int)
    d = SIZE//STRIDE
    valid = np.all((lattice>=0)&(lattice<d),axis=1)
    x,y = lattice[valid].T
    six = np.zeros((6,d,d),np.float32)
    six[:,y,x] = patterns[nearby][valid].T
    return features(raster), np.concatenate((labels(moved),six))


def train(seed,steps,threads):
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    corpus = RESULTS/'entrenamiento_corpus.json'
    notes = load(corpus)
    real = [r for r in notes if r['anotaciones'] and not r.get('simulada')]
    synthetic = [r for r in notes if r['anotaciones'] and r.get('simulada')]
    plain = [r for r in notes if not r['anotaciones']]
    group_size = Counter(r['grupo'] for r in real)
    weight = np.asarray([group_size[r['grupo']]**-.36 for r in real]); weight /= weight.sum()
    start = DEST/f'foto_{seed}.pt'
    network = SixPoints().to(memory_format=torch.channels_last)
    network.load_state_dict(torch.jit.load(str(start),map_location='cpu').state_dict())
    optim = torch.optim.AdamW(network.parameters(),lr=.00092,weight_decay=.00019)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.00013)
    values=[]
    began = perf_counter()
    for step in range(1,steps+1):
        masks = []
        for branch in rng.choice(3,10,p=(.64,.25,.11)):
            if branch == 0:
                note = real[rng.choice(len(real),p=weight)]
            else:
                collection = synthetic if branch == 1 else plain
                note = collection[rng.integers(len(collection))]
            masks.append(patch(note,rng))
        x,y = (torch.from_numpy(np.stack(chunks)) for chunks in zip(*masks,strict=True))
        predicted = network(x.contiguous(memory_format=torch.channels_last))
        positive = y[:,0] == 1.
        n = positive.sum().clamp(min=1.)
        p = predicted[:,0].sigmoid()
        focal = torch.where(positive,1.28*(1-p).pow(1.65),p.square()*(1-y[:,0]).pow(4.))
        presence = (F.binary_cross_entropy_with_logits(predicted[:,0],positive.float(),reduction='none')*focal).sum()/n
        target = y.permute(0,2,3,1)[positive]
        mined = predicted.permute(0,2,3,1)[positive]
        box = F.smooth_l1_loss(mined[:,1:9],target[:,1:9],beta=.24,reduction='sum') / (8*n)
        dots = F.binary_cross_entropy_with_logits(mined[:,9:],target[:,9:],reduction='sum') / (6*n)
        loss = presence+2.5*box+2.0*dots
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        anneal.step()
        values.append([float(k.detach()) for k in (presence,box,dots)])
        if step in (1,steps) or step%100==0:
            print('refuerzo',seed,step,np.mean(values[-40:],axis=0).round(4),round(perf_counter()-began),flush=True)
    with torch.inference_mode():
        traced = torch.jit.trace(network.eval(),torch.zeros((1,5,144,144)).contiguous(memory_format=torch.channels_last))
    output = RESULTS/f'recuperacion_{seed}.pt'
    traced.save(str(output))
    write(RESULTS/f'entrenamiento_{seed}.json',{'semilla':seed,'pasos':steps,'corpus_sha256':sha(corpus),'peso_sha256':sha(output),
                'inicio_sha256':sha(start),'muestras':{'foto':len(real),'sintetica':len(synthetic),'negativa':len(plain)}})


if __name__ == '__main__':
    a = ArgumentParser(description=__doc__)
    a.add_argument('--seed',type=int,choices=SEEDS,required=True)
    args = a.parse_args()
    train(args.seed,620,1)
