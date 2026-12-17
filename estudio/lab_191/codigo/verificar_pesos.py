"""Verifica los tres modelos publicados sin imágenes ni anotaciones."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

BASE = Path(__file__).resolve().parent
FORMAS = [(169, 48), (1, 48), (48, 16), (1, 16), (16, 1), (1, 1)]


def verificar():
    huellas = json.loads((BASE / "fijado.json").read_text("utf-8"))["huellas"]
    for semilla in (42, 123, 2026):
        archivo = BASE / f"dot_{semilla}.npz"
        sha = hashlib.sha256(archivo.read_bytes()).hexdigest()
        if sha != huellas[archivo.name]:
            raise ValueError(f"SHA-256 diferente en {archivo.name}")
        with zipfile.ZipFile(archivo) as contenedor:
            if contenedor.namelist() != [f"arr_{i}.npy" for i in range(6)]:
                raise ValueError(f"Contenido inesperado en {archivo.name}")
        with np.load(archivo, allow_pickle=False) as datos:
            total = 0
            for i, forma in enumerate(FORMAS):
                a = datos[f"arr_{i}"]
                if a.shape != forma or a.dtype != "<f4" or not np.isfinite(a).all():
                    raise ValueError(f"Parámetros inválidos en {archivo.name}, arr_{i}")
                total += a.size
        print(f"{archivo.name} OK | {total} parámetros | SHA-256 {sha}")


if __name__ == "__main__":
    verificar()
