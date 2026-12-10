"""Verifica la señal de una celda ampliada y su contexto inmediato."""
import numpy as np
import tensores_ocr as torch
from tensores_ocr import nn
from tensores_ocr import functional as F

from red_zoom import CellReader, crop, layer


def patches(raster, quads):
    centers = quads.mean(axis=1, keepdims=True)
    context = centers + (quads-centers) * np.float32([2.13,1.93])
    return np.concatenate((crop(raster, quads), crop(raster, context)), axis=1)


def normalized(gray):
    local = gray - F.avg_pool2d(gray, 11, 1, 5, count_include_pad=False)
    amplitude = local.square().mean((2,3), keepdim=True).add(1.5).sqrt()
    return torch.cat((local/(amplitude+1.18), local/8), dim=1).clamp(-6,6)


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = CellReader().features
        self.context = nn.Sequential(layer(4,12,2), layer(12,18,2), layer(18,21,2), layer(21,24,1), nn.AdaptiveAvgPool2d((3,3)))
        self.union = nn.Sequential(nn.Flatten(), nn.Linear(600,100), nn.SiLU(), nn.Linear(100,7))

    def forward(self, batch):
        data = batch.float()
        close = self.local(normalized(data[:, :2])).flatten(1)
        wide = self.context(normalized(data[:, 2:])).flatten(1)
        return self.union(torch.cat((close,wide),dim=1))


@torch.inference_mode()
def confidence(models, data):
    batch = torch.from_numpy(data).contiguous(memory_format=torch.channels_last)
    if not len(batch):
        return {key: np.empty(0, np.float32) for key in (*models, 'evidencia')}
    components = {key: torch.cat([model(chunk)[:, 0].sigmoid() for chunk in batch.split(256)]).numpy() for key, model in models.items()}
    return components | {'evidencia': np.mean(list(components.values()), axis=0)}
