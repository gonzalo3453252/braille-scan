"""Revisión localizada de los seis puntos en celdas ya detectadas."""
import math

import numpy as np
from PIL import Image
import tensores_ocr as torch


def patches(pixels, boxes):
    image = Image.fromarray(pixels)
    samples = np.empty((len(boxes), 48, 32), dtype=np.uint8)
    for i, (l, t, r, b) in enumerate(boxes):
        margin = .08 * max(r - l, b - t)
        a = max(0, min(image.width - 1, math.floor(l - margin)))
        c = max(a + 1, min(image.width, math.ceil(r + margin)))
        u = max(0, min(image.height - 1, math.floor(t - margin)))
        v = max(u + 1, min(image.height, math.ceil(b + margin)))
        samples[i] = np.asarray(image.crop((a, u, c, v)).resize((32, 48), Image.Resampling.BILINEAR))
    return samples


@torch.inference_mode()
def logits(model, pixels, lines):
    positions = [c['caja'] for row in lines for c in row]
    if not positions:
        return np.empty((0, 6), dtype=np.float32)
    samples = torch.from_numpy(patches(pixels, positions)[:, None]).contiguous(memory_format=torch.channels_last)
    return torch.cat([model(batch) for batch in samples.split(192)]).numpy()


def revised(lines, evidence, rule):
    if rule is None:
        return lines
    mask = 1 << np.arange(6)
    result = []
    offset = 0
    for row in lines:
        amended = []
        for cell in row:
            original = cell['patron']
            prediction = evidence[offset]
            changed = (original & mask > 0) != (prediction >= 0)
            margin = np.abs(prediction[changed])
            offset += 1
            if 1 <= len(margin) <= rule['puntos'] and margin.min() >= rule['margen'] and cell['confianza'] <= rule['deteccion']:
                replacement = int((prediction >= 0) @ mask)
                if replacement:
                    cell = cell | {'patron': replacement}
            amended.append(cell)
        result.append(amended)
    return result
