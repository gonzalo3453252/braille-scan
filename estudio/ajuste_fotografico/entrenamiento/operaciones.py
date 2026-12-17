"""Operaciones originales de preprocesamiento, asignación de cajas y pérdida."""
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.nn import functional as F
from red_centros import STRIDE, REG_SCALE

SIZE = 144


CELLS = SIZE // STRIDE


RADIUS = np.array([[0, .12, .22, .12, 0], [.12, .32, .60, .32, .12], [.22, .60, 1, .60, .22],
                   [.12, .32, .60, .32, .12], [0, .12, .22, .12, 0]], np.float32)


def labels(quads):
    center = quads.mean(axis=1)
    indices = np.rint(center / STRIDE).astype(int)
    keep = np.all((indices >= 0) & (indices < CELLS), axis=1)
    target = np.zeros((CELLS + 4, CELLS + 4), dtype=np.float32)
    geometry = np.zeros((8, CELLS, CELLS), dtype=np.float32)
    for quad, (x, y) in zip(quads[keep], indices[keep], strict=True):
        tile = target[y:y+5, x:x+5]
        np.maximum(tile, RADIUS, out=tile)
        geometry[:, y, x] = ((quad - np.array([x, y]) * STRIDE) / REG_SCALE).reshape(-1)
    return np.concatenate((target[2:-2, 2:-2][None], geometry), axis=0)


def objective(prediction, target):
    present = target[:, 0] == 1.
    density = present.sum().clamp(min=1)
    score = prediction[:, 0]
    p = score.sigmoid()
    weight = torch.where(present, (1-p).square(), p.square() * (1-target[:, 0])**4)
    contour = F.smooth_l1_loss(prediction[:, 1:9].permute(0,2,3,1)[present],
                              target[:, 1:9].permute(0,2,3,1)[present], beta=.23, reduction='sum') / (8*density)
    locations = (F.binary_cross_entropy_with_logits(score,present.float(),reduction='none')*weight).sum()/density
    dots = F.binary_cross_entropy_with_logits(prediction[:,9:].permute(0,2,3,1)[present],
                                             target[:,9:].permute(0,2,3,1)[present],reduction='sum')/(6*density)
    return locations + 2.4*contour + 1.85*dots, (locations, contour, dots)


def input_pixels(image_path):
    with Image.open(image_path) as opened:
        orientation = opened.getexif().get(274, 1)
        gray = ImageOps.exif_transpose(opened).convert('L')
        gray.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        return np.asarray(gray), orientation


def zoom_image(gray):
    return np.stack((gray, cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8,8)).apply(gray)), axis=-1)
