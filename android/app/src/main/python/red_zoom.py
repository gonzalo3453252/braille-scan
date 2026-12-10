"""Clasificación de los seis puntos en ampliaciones de la celda y sus bordes."""
import cv2
import numpy as np
import tensores_ocr as torch
from tensores_ocr import nn


HEIGHT, WIDTH = 48, 36
grid_x, grid_y = np.meshgrid(np.linspace(-.15, 1.15, WIDTH, dtype=np.float32),
                             np.linspace(-.10, 1.10, HEIGHT, dtype=np.float32))
GRID = np.stack(((1-grid_x)*(1-grid_y), grid_x*(1-grid_y), grid_x*grid_y, (1-grid_x)*grid_y), axis=-1)


def quads(boxes):
    return boxes[:, [[0, 1], [2, 1], [2, 3], [0, 3]]]


def crop(image, positions):
    patches = np.empty((len(positions), 2, HEIGHT, WIDTH), dtype=np.uint8)
    for start in range(0, len(positions), 256):
        portion = positions[start:start+256]
        maps = np.einsum('hwv,nvd->nhwd', GRID, portion, optimize=True).reshape(-1, WIDTH, 2)
        remapped = cv2.remap(image, maps, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        patches[start:start+len(portion)] = remapped.reshape(len(portion), HEIGHT, WIDTH, 2).transpose(0, 3, 1, 2)
    return patches


def layer(incoming, outgoing, stride):
    return nn.Sequential(nn.Conv2d(incoming, outgoing, 3, stride=stride, padding=1, bias=False),
                         nn.BatchNorm2d(outgoing), nn.SiLU())


class CellReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(layer(4, 16, 2), layer(16, 22, 2), layer(22, 22, 1),
                                      layer(22, 32, 2), layer(32, 32, 1), nn.AdaptiveAvgPool2d((4, 3)))
        self.read = nn.Sequential(nn.Flatten(), nn.Linear(384, 112), nn.SiLU(), nn.Linear(112, 70))

    def forward(self, sample):
        gray = sample.float()
        coarse = torch.nn.functional.avg_pool2d(gray, 11, stride=1, padding=5, count_include_pad=False)
        relief = gray - coarse
        amplitude = relief.square().mean((2, 3), keepdim=True).add(1.8).sqrt()
        normalized = torch.cat((relief / (amplitude + 1.3), relief / 8), dim=1)
        return self.read(self.features(normalized.clamp(-6, 6)))


@torch.inference_mode()
def predict(model, page, positions):
    return predict_crops(model, crop(page, positions))


@torch.inference_mode()
def predict_crops(model, patches):
    prepared = torch.from_numpy(patches).contiguous(memory_format=torch.channels_last)
    if not len(prepared):
        return np.empty((0, 64), dtype=np.float32)
    logit = torch.cat([model(chunk) for chunk in prepared.split(192)])
    bits = logit[:, 64:]
    table = (torch.arange(64)[:, None] >> torch.arange(6)) & 1
    joint = torch.nn.functional.logsigmoid(bits) @ table.T.float()
    joint += torch.nn.functional.logsigmoid(-bits) @ (1 - table.T).float()
    return torch.softmax(logit[:, :64] + .24 * joint, dim=1).numpy()
