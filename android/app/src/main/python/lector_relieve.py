"""Lee fotos de páginas en relieve y devuelve sus celdas en braille Unicode."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
import tensores_ocr as torch
from tensores_ocr import functional as F

from geometria_foto import filter_relief


STRIDE = 4


def relief(gray):
    gray = gray.astype(np.float32) / 255
    local = gray - cv2.GaussianBlur(gray, (0, 0), 2.6)
    background = cv2.GaussianBlur(gray, (0, 0), 11)
    spread = np.sqrt(cv2.GaussianBlur(local ** 2, (0, 0), 12) + .00014)
    return np.stack([np.clip(local / spread, -5, 5), np.clip((gray - background) / spread, -5, 5),
                     np.clip((gray - .50) * 4, -2, 2)])


def decode_cells(output, floor):
    score = output[0].sigmoid()
    peaks = (F.max_pool2d(score[None], 3, stride=1, padding=1)[0] == score) & (score >= floor)
    y, x = torch.where(peaks)
    points = torch.stack([x, y]) + output[1:3, y, x].clamp(-.65, .65)
    points = points.T.numpy() * STRIDE
    boxes = np.c_[points - [7.3, 11.5], points + [7.3, 11.5]]
    return np.c_[boxes, score[y, x].numpy(), output[3:, y, x].T.numpy()]


def read_cells(model, gray, floor=.22):
    channels = torch.from_numpy(relief(gray)[None]).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        return decode_cells(model(channels)[0], floor)


def recognize(model, photo):
    photo = ImageOps.exif_transpose(photo).convert('L')
    photo.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    pixels = np.asarray(photo)
    locations = read_cells(model, pixels, floor=.10)
    lines = filter_relief(pixels, locations, score_floor=.30)
    text = '\n'.join(''.join(chr(0x2800 + cell['patron']) for cell in row) for row in lines)
    return {'texto_braille': text, 'celdas': sum(map(len, lines)), 'renglones': lines, 'ancho': photo.width, 'alto': photo.height}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Lee braille de seis puntos en una foto de una página en relieve.')
    parser.add_argument('foto', type=Path)
    parser.add_argument('--modelo', type=Path, default=Path(__file__).with_name('modelo_relieve.pt'))
    parser.add_argument('--json', type=Path, help='Guarda el braille y las cajas de las celdas.')
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    reader = torch.jit.load(str(args.modelo), map_location='cpu').eval()
    with Image.open(args.foto) as image:
        result = recognize(reader, image)
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    else:
        print(result['texto_braille'])
