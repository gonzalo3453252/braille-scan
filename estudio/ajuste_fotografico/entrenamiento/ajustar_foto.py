"""Afina el detector de seis puntos con fotos de entrenamiento de Angelina."""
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
TARGET_WIDTH = 15.

@lru_cache(maxsize=80)
def image_and_boxes(path, annotations):
    with Image.open(path) as picture:
        raw = np.asarray(picture.convert('L'))
    normalized = np.asarray(annotations, dtype=np.float32).reshape(-1, 5)
    boxes = normalized[:, :4] * np.tile(raw.shape[::-1], 2)
    patterns = normalized[:, 4].astype(int)
    quads = boxes[:, (0, 1, 2, 1, 2, 3, 0, 3)].reshape(-1, 4, 2).astype(np.float32)
    return raw, quads, ((patterns[:, None] & (1 << np.arange(6))) != 0).astype(np.float32)


def training_tile(row, rng):
    image, quads, dots = image_and_boxes(row['archivo'], tuple(map(tuple, row['anotaciones'])))
    centers = quads.mean(axis=1)
    if len(centers):
        chosen = rng.integers(len(centers))
        width = quads[chosen, 1, 0] - quads[chosen, 0, 0]
        scale = np.clip(TARGET_WIDTH / max(width, 2.) * rng.uniform(.75, 1.32), .13, 2.9)
        aim = centers[chosen] + rng.uniform(-.27, .27, 2)*SIZE/scale
    else:
        scale = rng.uniform(.38, 1.4)
        aim = rng.uniform([0, 0], image.shape[::-1])
    affine = cv2.getRotationMatrix2D(tuple(aim), float(rng.uniform(-9., 9.)), float(scale)).astype(np.float32)
    affine[:, 2] += .5 * SIZE - aim
    tile = cv2.warpAffine(image, affine, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < .64:
        tile = np.clip(tile.astype(np.float32) * rng.uniform(.69, 1.35) + rng.uniform(-16., 19.), 0, 255).astype(np.uint8)
    near = np.all(abs(centers - aim) < .82 * SIZE / scale, axis=1)
    boxes = quads[near] @ affine[:, :2].T + affine[:, 2]
    index = np.rint(boxes.mean(axis=1) / STRIDE).astype(int)
    d = SIZE // STRIDE
    valid = np.all((index >= 0) & (index < d), axis=1)
    x, y = index[valid].T
    masks = np.zeros((6, d, d), np.float32)
    masks[:, y, x] = dots[near][valid].T
    return features(tile), np.concatenate([labels(boxes), masks])


def train(seed, steps, batch, threads):
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = load(DEST / 'corpus.json')['train']
    positives, negatives = ([r for r in data if bool(r['anotaciones']) == choice] for choice in (True, False))
    network = SixPoints().to(memory_format=torch.channels_last)
    checkpoint = INITIAL / f'seis_{seed}_620.pt'
    network.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    optimizer = torch.optim.AdamW(network.parameters(), lr=.00125, weight_decay=.00018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.00012)
    history, start = [], perf_counter()
    for step in range(1, steps + 1):
        tiles = []
        for _ in range(batch):
            pool = negatives if negatives and rng.random() < .10 else positives
            tiles.append(training_tile(pool[rng.integers(len(pool))], rng))
        inputs, targets = (torch.from_numpy(np.stack(channel)) for channel in zip(*tiles))
        loss, values = objective(network(inputs.contiguous(memory_format=torch.channels_last)), targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        history.append([float(v.detach()) for v in values])
        if step == 1 or step % 80 == 0 or step == steps:
            print(seed, step, np.round(np.mean(history[-40:], axis=0), 4), round(perf_counter()-start, 1), flush=True)
    with torch.inference_mode():
        exported = torch.jit.trace(network.eval(), torch.zeros((1, 5, 144, 144)).contiguous(memory_format=torch.channels_last))
    name = DEST / f'foto_{seed}.pt'
    exported.save(str(name))
    write(DEST / f'entrenamiento_{seed}.json', {'semilla': seed, 'pasos': steps, 'lote': batch, 'fotos': len(data),
          'corpus_sha256': sha(DEST / 'corpus.json'), 'inicio_sha256': sha(checkpoint), 'peso_sha256': sha(name),
          'perdidas_ultimos_40': np.mean(history[-40:], axis=0).tolist(), 'segundos': perf_counter()-start})


if __name__ == '__main__':
    a = ArgumentParser(description=__doc__)
    a.add_argument('--seed',type=int,choices=SEEDS,required=True)
    args = a.parse_args()
    train(args.seed,680,10,2)
