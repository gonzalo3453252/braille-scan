"""Entrada del lector autónomo desde Android."""
from copy import deepcopy
import faulthandler
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from threading import local
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageOps

from ejecutar_relectura import PatternReader
from lector_fotos import SEEDS, reading
import lectura_paralela
import ort_android


ENGINE = "rescate-franjas-android-1.9.1"
workers = local()
folder = None
fault_stream = None


class MobileReader(PatternReader):
    def __init__(self, path):
        super().__init__(path)
        self.shared = {}

    def observations(self, pixels, individual):
        if individual not in self.shared:
            self.shared[individual] = deepcopy(super().observations(pixels, individual))
        return deepcopy(self.shared[individual])

    def clear(self):
        self.shared.clear()
        if self.v5 is not None:
            self.v5.shared.clear()


def initialize(path, library, threads, concurrent=False):
    global folder
    folder = Path(path)
    cv2.setNumThreads(1)
    ort_android.configure(library, folder, threads)
    lectura_paralela.enabled = concurrent


def format_braille(rows):
    widths = [cell["caja"][2] - cell["caja"][0] for row in rows for cell in row]
    if not widths:
        return ""
    width = median(widths)
    centers = [[(cell["caja"][0] + cell["caja"][2]) / 2 for cell in row] for row in rows]
    gaps = [[right - left for left, right in zip(line, line[1:])] for line in centers]
    distances = sorted(gap for line in gaps for gap in line if 0.65 * width <= gap <= 2.8 * width)
    pitch = max(width, distances[int(len(distances) * 0.35)]) if distances else 1.5 * width
    lines = []
    for row, deltas in zip(rows, gaps, strict=True):
        displayed = []
        for i, cell in enumerate(row):
            pattern = cell["patron"]
            if i > 0 and pattern and row[i - 1]["patron"] and deltas[i - 1] >= 1.7 * pitch:
                displayed.append("\u2800")
            displayed.append(chr(0x2800 + pattern))
        lines.append("".join(displayed))
    return "\n".join(lines)


def read_file(path, profile, fault_log=""):
    global fault_stream
    if profile in ("frente", "reverso", "canonico","celda","banco_escaneo"):
        from entrada_externa import run
        return run(path,profile,folder)
    if not fault_log:
        return read_photo(path, profile)
    if fault_stream is None:
        fault_stream = open(fault_log, "w", buffering=1)
        faulthandler.enable(fault_stream, all_threads=False)
    ort_android.diagnostic.enabled = True
    try:
        return read_photo(path, profile)
    finally:
        ort_android.diagnostic.enabled = False


def read_photo(path, profile):
    started = monotonic()
    path = Path(path)
    profiles = ("general", "doble-cara") if profile == "ambos" else (profile,)
    if not hasattr(workers, "reader"):
        workers.reader = MobileReader(folder)
    reader = workers.reader
    try:
        with Image.open(path) as source:
            oriented = ImageOps.exif_transpose(source)
            gray = oriented.convert("L")
            detail = gray.copy()
            colors = oriented.convert("RGB")
            gray.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            colors.thumbnail((440, 440), Image.Resampling.LANCZOS)
            detail.thumbnail((2700, 2700), Image.Resampling.LANCZOS)
            low = np.asarray(gray)
            color = np.asarray(colors)
            native = np.asarray(detail)
    except (OSError, ValueError, Image.DecompressionBombError):
        return json.dumps({"error": "formato"})
    results = {}
    try:
        for mode in profiles:
            ort_android.trace("perfil", mode, low.shape)
            outcome = reader.read(low, SimpleNamespace(perfil=mode, condicion=None), color, native)
            sequence = reading(outcome)
            braille = format_braille(outcome["renglones"])
            if "".join(c for c in braille if "\u2801" <= c <= "\u283f") != sequence:
                raise RuntimeError("La presentación cambió las celdas reconocidas")
            results[mode] = {"braille": braille, "celdas": len(sequence),
                             "revisar": bool(outcome.get("revisar", False))}
    finally:
        reader.clear()
    with path.open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return json.dumps({"motor": ENGINE, "sha256": digest.hexdigest(), "semillas": list(SEEDS),
                       "segundos": round(monotonic() - started, 3), "lecturas": results}, ensure_ascii=False)
