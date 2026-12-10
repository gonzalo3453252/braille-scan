"""Detección densa de centros y del contorno de cada celda braille."""
import cv2
import numpy as np
from tensores_ocr import nn
import tensores_ocr as torch


STRIDE = 4
REG_SCALE = 18.0


def features(pixels):
    gray = pixels.astype(np.float32)
    fine = cv2.GaussianBlur(gray, (0, 0), .74)
    mid = cv2.GaussianBlur(gray, (0, 0), 4.3)
    base = cv2.GaussianBlur(gray, (0, 0), 15.)
    relief = fine - mid
    scale = np.sqrt(cv2.GaussianBlur(relief ** 2, (0, 0), 5.2) + 1.6)
    return np.clip(np.stack((relief / (1.0 + scale), (gray - fine) / 6.,
                            (gray - mid) / 8., (mid - base) / 8., (base - 147.) / 43.)), -7., 7.)


def block(n, m, stride=1, dilation=1):
    return nn.Sequential(nn.Conv2d(n, m, 3, stride=stride, padding=dilation, dilation=dilation, bias=False),
                         nn.BatchNorm2d(m), nn.SiLU())


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(block(5, 16, 2), block(16, 20), block(20, 26, 2))
        self.native = nn.Sequential(block(26, 30), block(30, 30))
        self.context = nn.Sequential(block(30, 34, dilation=2), block(34, 34, dilation=3), block(34, 30))
        self.head = nn.Sequential(block(60, 29), nn.Conv2d(29, 9, 1))
        nn.init.constant_(self.head[-1].bias[0], -3.1)

    def forward(self, data):
        close = self.native(self.front(data))
        return self.head(torch.cat((close, self.context(close)), dim=1))
