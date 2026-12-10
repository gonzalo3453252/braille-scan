"""Correcciones condicionadas por píxeles y geometría, sin metadatos de referencia."""
import cv2
import numpy as np
from PIL import Image

from optica import limpiar_trama, limpiar_trama_local, realzar_relieve
from reticula import coordinates


def rectify(pixels, cells):
    if len(cells) < 30:
        return None
    _, _, _, guide = coordinates(cells)
    if guide is None:
        return None
    origin, span, coeff = guide
    if abs(coeff[0]) < .13 and abs(coeff[2]) < .20:
        return None
    x, y = origin
    center = np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]])
    projection = np.array([[1., 0., 0.], [-coeff[0], 1., 0.], [coeff[2] / span[1], 0., 1.]])
    M = center @ projection @ np.linalg.inv(center)
    h, w = pixels.shape
    corners = np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])
    if np.min(corners[0, :, 0] * M[2, 0] + M[2, 2]) < .55:
        return None
    bounds = cv2.perspectiveTransform(corners, M)[0]
    left = np.floor(bounds.min(axis=0)).astype(int)
    right = np.ceil(bounds.max(axis=0)).astype(int)
    size = tuple(int(v + 1) for v in right - left)
    if not (.72 * w < size[0] < 1.38 * w and .72 * h < size[1] < 1.38 * h):
        return None
    shift = np.array([[1., 0., -left[0]], [0., 1., -left[1]], [0., 0., 1.]])
    M = shift @ M
    return cv2.warpPerspective(pixels, M, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), np.linalg.inv(M)


def paper_rectify(pixels):
    h, w = pixels.shape
    small = cv2.resize(pixels, (max(16, w // 3), max(16, h // 3)), interpolation=cv2.INTER_AREA)
    dark, light = np.quantile(small, [.13, .66])
    if light - dark < 34:
        return None
    threshold = cv2.GaussianBlur(small, (9, 9), 0) >= .57 * dark + .43 * light
    contours, _ = cv2.findContours(threshold.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    q = cv2.approxPolyDP(hull, .024 * cv2.arcLength(hull, True), True).reshape(-1, 2)
    if len(q) != 4 or cv2.contourArea(hull) < .51 * small.size:
        return None
    points = sorted(q, key=lambda p: p[1])
    a, b = sorted(points[:2], key=lambda p: p[0])
    d, c = sorted(points[2:], key=lambda p: p[0])
    src = np.float32([a, b, c, d]) * np.float32([w / small.shape[1], h / small.shape[0]])
    edges = np.roll(src, -1, 0) - src
    lean = np.abs(edges[:, [1, 0, 1, 0]].diagonal()) / np.maximum(1., np.linalg.norm(edges, axis=1))
    contained = (src[:, 0] > .015 * w) & (src[:, 0] < .982 * w) & (src[:, 1] > .015 * h) & (src[:, 1] < .982 * h)
    if np.count_nonzero(contained) < 2 or np.max(lean) < .13:
        return None
    wt = int(round(.5 * (np.linalg.norm(edges[0]) + np.linalg.norm(edges[2]))))
    ht = int(round(.5 * (np.linalg.norm(edges[1]) + np.linalg.norm(edges[3]))))
    if not (.64 * w <= wt * 1.15 and .64 * h <= ht * 1.15):
        return None
    margin = 18
    dst = np.float32([[margin, margin], [wt + margin, margin], [wt + margin, ht + margin], [margin, ht + margin]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(pixels, M, (wt + 2 * margin, ht + 2 * margin), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE), np.linalg.inv(M)


def alternatives(pixels, nominal):
    screen, amplitude = limpiar_trama(Image.fromarray(pixels))
    if amplitude >= .93:
        yield 'trama', np.asarray(screen), None
        localized, amplitude_local = limpiar_trama_local(screen)
        if amplitude_local >= .64:
            yield 'trama_local', np.asarray(localized), None
    brightness = float(np.quantile(pixels, .69))
    absolute_signal = float(np.quantile(np.abs(pixels.astype(np.float32) - cv2.GaussianBlur(pixels, (0, 0), 2.)), .88))
    if brightness < 147 or (brightness < 178 and absolute_signal < 3.0):
        boosted = np.asarray(realzar_relieve(Image.fromarray(pixels)))
        if brightness < 117:
            boosted = np.clip(boosted.astype(np.float32) * 1.12 + 3, 0, 255).astype(np.uint8)
        yield 'relieve', boosted, None
    cleaned = rectify(pixels, nominal[nominal[:, 4] >= .42])
    if cleaned is not None:
        yield 'perspectiva', *cleaned
    paper = paper_rectify(pixels)
    if paper is not None:
        yield 'bordes', *paper


def source_coordinates(lines, inverse):
    for line in lines:
        for cell in line:
            l, t, r, b = cell['caja']
            corners = np.float32([[[l, t], [r, t], [r, b], [l, b]]])
            square = cv2.perspectiveTransform(corners, inverse)[0]
            cell['caja'] = [*square.min(0).tolist(), *square.max(0).tolist()]
    return lines


def geometry_quality(lines):
    count = sum(map(len, lines))
    mass = sum(sum(cell['confianza'] ** 2 for cell in row) * (.53 + .47 * min(1., len(row) / 4)) for row in lines)
    return count, mass


def choose(base, better, rule):
    if rule is None:
        return 'base', base
    n, quality = geometry_quality(base[0])
    best = ('base', base)
    best_score = quality
    for name, result in better.items():
        count, mass = geometry_quality(result[0])
        if count < max(7, n * .78) or (n >= 30 and count > rule['crecimiento'] * n):
            continue
        if mass >= max(4., best_score * rule['ganancia']) and (n < 6 or mass / max(1, count) >= rule['confianza'] * quality / n):
            best, best_score = (name, result), mass
    return best
