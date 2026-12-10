"""Consistencia óptica de luces y sombras en los puntos de una cara del papel."""
import cv2
import numpy as np


def optics(pixels, lines):
    cells = [c for row in lines for c in row]
    count = len(cells)
    if count < 28:
        return None
    boxes = np.array([c['caja'] for c in cells], np.float32)
    w, h = (boxes[:, 2:] - boxes[:, :2]).T
    centers = (boxes[:, :2] + boxes[:, 2:]) * .5
    dx = np.array([-.25, -.25, -.25, .25, .25, .25], np.float32)
    dy = np.array([-.31, 0., .31, -.31, 0., .31], np.float32)
    x = centers[:, 0, None] + w[:, None] * dx[None]
    y = centers[:, 1, None] + h[:, None] * dy[None]
    band = pixels.astype(np.float32)
    blur = np.clip(float(np.median(w)) * .092, .8, 3.1)
    band = cv2.GaussianBlur(band, (0, 0), blur) - cv2.GaussianBlur(band, (0, 0), 3.1 * blur)
    tensor = []
    for a, b in ((1, 0), (0, 1)):
        derivative = cv2.Sobel(band, cv2.CV_32F, a, b, ksize=3)
        tensor.append(cv2.remap(derivative, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    gradient = np.stack(tensor, axis=2)
    active = (np.array([c['patron'] for c in cells])[:, None] & (1 << np.arange(6))[None]) > 0
    magnitude = np.linalg.norm(gradient, axis=2)
    vector = (gradient * active[:, :, None]).sum(axis=1)
    total = (magnitude * active).sum(axis=1)
    length = np.linalg.norm(vector, axis=1)
    coherence = length / np.maximum(.01, total)
    direction = vector / np.maximum(.01, length[:, None])
    avg = total / active.sum(axis=1)
    confidence = np.array([c['confianza'] for c in cells])
    relative = avg / max(.015, np.quantile(avg, .72))
    reliable = (relative >= .43) & (coherence > .64)
    if reliable.sum() < 24:
        return None
    weights = confidence ** 2 * coherence * np.clip(relative, .12, 1.75) * reliable
    theta = np.linspace(-np.pi, np.pi, 61, endpoint=False)
    axis = np.c_[np.cos(theta), np.sin(theta)]
    projection = direction @ axis.T
    votes = (np.maximum(0, projection - .48) * weights[:, None]).sum(axis=0)
    cosine = projection[:, np.argmax(votes)]
    mass = weights.sum()
    pos = float(weights[cosine > .62].sum() / mass)
    neg = float(weights[cosine < -.62].sum() / mass)
    return cosine, coherence, relative, confidence, pos, neg


def screen(lines, analysis, rule):
    if analysis is None or not rule:
        return lines
    cosine, coherence, strength, confidence, pos, neg = analysis
    if pos < rule['lado'] or neg < .065:
        return lines
    reverse = (cosine < -rule['opuesto']) & (coherence >= .56)
    remove = reverse & ((strength < rule['contraste']) | (confidence < .57))
    it = iter(remove)
    return [kept for row in lines if (kept := [cell for cell in row if not next(it)])]
