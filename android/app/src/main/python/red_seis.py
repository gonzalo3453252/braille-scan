"""Predice posición, contorno y los seis puntos en un mismo mapa."""
import tensores_ocr as torch
from tensores_ocr import nn

from red_centros import Detector


class SixPoints(Detector):
    def __init__(self):
        super().__init__()
        self.head[-1] = nn.Conv2d(29, 15, 1)

    def initialize(self, weights):
        original = weights.copy()
        for name in ('head.1.weight', 'head.1.bias'):
            self.state_dict()[name][:9].copy_(original.pop(name))
        missing, extra = self.load_state_dict(original, strict=False)
        assert sorted(missing) == ['head.1.bias', 'head.1.weight'] and not extra
