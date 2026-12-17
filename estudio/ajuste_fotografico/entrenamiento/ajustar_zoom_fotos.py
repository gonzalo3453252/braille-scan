"""Entrena la relectura de celdas en las fotos de papel de la misma partición."""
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
from scipy.spatial import cKDTree
from operaciones import input_pixels, zoom_image
from red_zoom import CellReader, quads, crop

def box_pool(note, rng):
    pixels, orientation = input_pixels(Path(note['archivo']))
    assert orientation == 1
    image_shape = np.asarray(pixels.shape[::-1])
    raster = zoom_image(pixels)
    raw = np.asarray(note['anotaciones'], dtype=np.float32).reshape(-1,5)
    boxes = raw[:, :4] * np.tile(image_shape, 2)
    labels = raw[:, 4].astype(np.uint8)
    if len(raw):
        dimensions = boxes[:, 2:4]-boxes[:, :2]
        centers = (boxes[:, 2:4]+boxes[:, :2])*.5
        size = np.median(dimensions, axis=0)
        distortions = (rng.uniform(-.15,.15, (len(boxes),4)) * np.tile(dimensions,(1,2))).astype(np.float32)
        perturbed = boxes+distortions
        anchor = centers[rng.choice(len(centers), size=max(55,len(centers)//2))]
        nearby = anchor + rng.uniform(-4, 4, anchor.shape)*size
        spaced = cKDTree(centers/size).query(nearby/size)[0] > .85
        vacant = nearby[spaced]
    else:
        size = np.array([16., 25.]) * rng.uniform(.48,1.6)
        vacant = rng.uniform(size*.5, image_shape-size*.5, (38,2))
        perturbed = boxes
    vacancies = np.c_[vacant-size*.5, vacant+size*.5]
    targets = np.concatenate((labels, labels, np.zeros(len(vacancies), np.uint8)))
    return crop(raster, quads(np.vstack((boxes, perturbed, vacancies)).astype(np.float32))), targets


def cache():
    rng = np.random.default_rng(42123)
    cv2.setNumThreads(1)
    packs = []
    for i, row in enumerate(load(DEST/'corpus.json')['train'], start=1):
        assert sha(Path(row['archivo'])) == row['sha256_foto']
        packs.append(box_pool(row, rng))
        if i % 32 == 0:
            print('recortes', i, flush=True)
    inputs, labels = (np.concatenate(group) for group in zip(*packs, strict=True))
    np.save(DEST/'zoom_recortes.npy', inputs)
    np.save(DEST/'zoom_patrones.npy', labels)
    print(len(labels), 'recortes', int((labels == 0).sum()), 'sin celda', flush=True)


def train(seed, steps):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = np.load(DEST/'zoom_recortes.npy', mmap_mode='r')
    y = np.load(DEST/'zoom_patrones.npy')
    model = CellReader().to(memory_format=torch.channels_last)
    initial = INITIAL/f'recorte_{seed}.pt'
    model.load_state_dict(torch.load(initial, weights_only=True, map_location='cpu'))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00105, weight_decay=.00017)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00012)
    bits_matrix = ((torch.arange(64)[:, None] >> torch.arange(6)) & 1).float()
    start, scores = perf_counter(), []
    for step in range(1, steps+1):
        choice = rng.integers(len(y), size=128)
        raster = torch.from_numpy(x[choice]).contiguous(memory_format=torch.channels_last)
        target = torch.from_numpy(y[choice]).long()
        out = model(raster)
        loss = F.cross_entropy(out[:, :64], target)+.30*F.binary_cross_entropy_with_logits(out[:, 64:], bits_matrix[target])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        scores.append(float((out[:, :64].detach().argmax(dim=1) == target).float().mean()))
        if step in (1, steps) or step % 80 == 0:
            print(seed, 'zoom', step, round(np.mean(scores[-40:]),4), round(perf_counter()-start,1), flush=True)
    output = DEST/f'zoom_foto_{seed}.pt'
    traced = torch.jit.trace(model.eval(), torch.zeros((1,2,48,36), dtype=torch.uint8).contiguous(memory_format=torch.channels_last))
    traced.save(str(output))
    write(DEST/f'entrenamiento_zoom_{seed}.json', {'semilla':seed, 'pasos':steps, 'recortes':len(y),
          'peso_sha256':sha(output), 'inicio_sha256':sha(initial), 'corpus_sha256':sha(DEST/'corpus.json')})


if __name__ == '__main__':
    a = ArgumentParser(description=__doc__)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument('--cache',action='store_true')
    g.add_argument('--seed',type=int,choices=SEEDS)
    args = a.parse_args()
    if args.cache:
        cache()
    else:
        train(args.seed,360)
