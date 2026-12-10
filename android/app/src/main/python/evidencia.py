"""Verificador de presencia de braille en varias regiones de la página."""
import cv2
import numpy as np
import tensores_ocr as torch
from tensores_ocr import nn

from entrada import channels


class Evidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 12, 5, padding=2, stride=2, bias=False), nn.BatchNorm2d(12), nn.SiLU(),
            nn.Conv2d(12, 24, 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(24), nn.SiLU(),
            nn.Conv2d(24, 36, 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(36), nn.SiLU(),
            nn.Conv2d(36, 40, 3, padding=1, stride=2, bias=False), nn.BatchNorm2d(40), nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, sample):
        encoded = self.encoder(sample)
        mean = encoded.mean(dim=(2, 3))
        strongest = encoded.amax(dim=(2, 3))
        return self.head(torch.cat((mean, strongest), dim=1))[:, 0]


def local_patches(pixels, lines, scale):
    centers = [(c['caja'][0] + .5 * (c['caja'][2] - c['caja'][0]),
                c['caja'][1] + .5 * (c['caja'][3] - c['caja'][1])) for row in lines for c in row]
    if not centers:
        return None
    centers = np.asarray(centers, dtype=np.float32)
    selection = np.unique(np.linspace(0, len(centers) - 1, min(22, len(centers)), dtype=int))
    h, w = pixels.shape
    rows = []
    for x, y in centers[selection]:
        px, py = np.clip([x, y], [0, 0], [w - 1, h - 1])
        matrix = np.float32([[scale, 0, 64 - scale * px], [0, scale, 64 - scale * py]])
        patch = cv2.warpAffine(pixels, matrix, (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        rows.append(channels(patch))
    return torch.from_numpy(np.stack(rows)).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def confidence(models, pixels, lines, scale):
    patches = local_patches(pixels, lines, scale)
    if patches is None:
        return {'pico': 0., 'media_fuerte': 0., 'mediana': 0.}
    scores = torch.stack([net(patches) for net in models]).mean(dim=0).sigmoid().numpy()
    top = np.sort(scores)[-min(4, len(scores)):]
    return {'pico': float(top[-1]), 'media_fuerte': float(top.mean()), 'mediana': float(np.median(scores))}
