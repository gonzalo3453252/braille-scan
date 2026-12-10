"""Operaciones de arreglos usadas en el lector, con los modelos ejecutados en ONNX."""
from contextlib import ContextDecorator, nullcontext
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.special import expit

from ort_android import Session


channels_last = object()


class Tensor(np.ndarray):
    def numpy(self):
        return np.asarray(self)

    def cpu(self):
        return self

    def contiguous(self, memory_format=None):
        return from_numpy(np.ascontiguousarray(self))

    def split(self, size):
        return [self[start:start + size] for start in range(0, len(self), size)]

    def sigmoid(self):
        return expit(self)

    def clamp(self, minimum, maximum):
        return np.clip(self, minimum, maximum)

    def float(self):
        return self.astype(np.float32, copy=False)

    def mean(self, *args, dim=None, **kwargs):
        if dim is not None:
            kwargs["axis"] = dim
        return super().mean(*args, **kwargs)


def from_numpy(array):
    return np.asarray(array).view(Tensor)


def stack(arrays, dim=0):
    return from_numpy(np.stack(arrays, axis=dim))


def cat(arrays, dim=0):
    return from_numpy(np.concatenate(arrays, axis=dim))


def where(mask):
    return tuple(from_numpy(row) for row in np.where(mask))


def arange(count):
    return from_numpy(np.arange(count))


def softmax(array, dim):
    scaled = np.exp(array - np.max(array, axis=dim, keepdims=True))
    return scaled / scaled.sum(axis=dim, keepdims=True)


class inference_mode(nullcontext, ContextDecorator):
    pass


def max_pool2d(array, kernel_size, stride, padding):
    if array.ndim != 3 or stride != 1 or padding != kernel_size // 2:
        raise ValueError("Forma inesperada en el filtro de relieve")
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return stack([cv2.dilate(layer, kernel) for layer in array])


class Model:
    def __init__(self, filename):
        self.runner = Session(Path(filename).with_suffix(".onnx"))

    def eval(self):
        return self

    def __call__(self, array):
        return from_numpy(self.runner(array))


@lru_cache(maxsize=32)
def load_model(filename, map_location="cpu"):
    if map_location != "cpu":
        raise ValueError("El lector local usa la CPU")
    return Model(filename)


class TrainingModule:
    def __init__(self):
        raise TypeError("El lector usa los pesos ya exportados")


functional = SimpleNamespace(logsigmoid=lambda value: -np.logaddexp(0, -value), max_pool2d=max_pool2d)
nn = SimpleNamespace(Module=TrainingModule, functional=functional)
jit = SimpleNamespace(load=load_model)
