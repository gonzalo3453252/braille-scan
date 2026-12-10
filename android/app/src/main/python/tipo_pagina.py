"""Clasificación de página mediante contraste y asimetría de trazos."""
import cv2
import numpy as np


def descriptors(gray):
    h, w = gray.shape
    factor = min(1., 590 / max(h, w))
    values = cv2.resize(gray, (max(16, round(w * factor)), max(16, round(h * factor))), interpolation=cv2.INTER_AREA)
    h, w = values.shape
    inset_y, inset_x = int(h * .07), int(w * .07)
    center = values[inset_y:h - inset_y, inset_x:w - inset_x].astype(np.float32)
    h, w = center.shape
    words = []
    for sigma in (1.8, 3.5, 6.2):
        detail = center - cv2.GaussianBlur(center, (0, 0), sigma)
        local = []
        for yy in np.array_split(np.arange(h), 4):
            for xx in np.array_split(np.arange(w), 4):
                patch = detail[np.ix_(yy, xx)]
                if np.median(center[np.ix_(yy, xx)]) < 45:
                    continue
                low, high = np.quantile(patch, [.025, .975])
                dark = max(0., -float(low))
                bright = max(0., float(high))
                ink = np.maximum(0., -patch - 11).sum()
                light = np.maximum(0., patch - 11).sum()
                local.append((np.log1p(dark), np.log1p(bright), np.log((dark + 2.) / (bright + 2.)),
                              float(ink / (25. + light + ink)), float(np.mean(patch < -17))))
        if local:
            words.extend(np.quantile(np.asarray(local), (.45, .76, .92), axis=0).ravel().tolist())
        else:
            words.extend([0.] * 15)
    words.extend((np.quantile(center, [.10, .50, .90, .98]) / 255).tolist())
    return np.array(words, dtype=np.float64)


def probability(gray, model):
    x = descriptors(gray)
    features = np.clip((x - model['centro']) / model['escala'], -5., 5.)
    logits = features @ np.asarray(model['coeficientes']).T + model['sesgo']
    return float(1 / (1 + np.exp(-np.clip(logits.mean(), -30, 30))))
