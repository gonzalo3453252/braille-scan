"""Señales de color y textura para habilitar la relectura de papel fotografiado."""
import cv2
import numpy as np
from PIL import Image,ImageOps

from fusion_celdas import probabilities


def raster_color(source):
    image=ImageOps.exif_transpose(source).convert('RGB')
    image.thumbnail((440,440),Image.Resampling.LANCZOS)
    return np.asarray(image)


def native_gray(source):
    image=ImageOps.exif_transpose(source).convert('L')
    image.thumbnail((2700,2700),Image.Resampling.LANCZOS)
    return np.asarray(image)


def features(color):
    image=color.astype(np.float32)
    luminance=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    y=luminance.reshape(-1).astype(float)
    channels=image.reshape(-1,3).astype(float)
    model=np.c_[y-y.mean(),np.ones(len(y))]
    coefficient=np.linalg.lstsq(model[::3],channels[::3],rcond=None)[0]
    residual=(channels-model@coefficient).reshape(image.shape)
    chroma=np.ptp(image,axis=2)
    values=[abs(np.log((color.shape[0]+1)/(color.shape[1]+1)))]
    values.extend(np.log1p(np.quantile(abs(residual),(.5,.78,.91,.985),axis=(0,1))).flatten())
    values.extend(np.log1p(np.quantile(chroma,(.1,.5,.85,.97))))
    values.extend(np.log1p(np.quantile(luminance,(.02,.18,.47,.76,.96))))
    for sigma in (1.,4.,11.):
        soft=cv2.GaussianBlur(luminance,(0,0),sigma)
        detail=luminance-soft
        regions=[detail[a[0]:a[-1]+1,b[0]:b[-1]+1].std() for a in np.array_split(np.arange(detail.shape[0]),4)
                 for b in np.array_split(np.arange(detail.shape[1]),4) if len(a) and len(b)]
        values.extend(np.log1p(np.quantile(regions,(.13,.40,.67,.88))))
        values.extend(np.log1p(np.quantile(abs(detail),(.54,.8,.95))))
    return np.asarray(values)


def permits_revision(color,policy):
    if color is None:
        return False
    return bool(probabilities(features(color),policy['modelo'])>=policy['umbral'])
