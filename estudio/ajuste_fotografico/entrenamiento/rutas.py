"""Las rutas de escritura se limitan a la salida local indicada por el operador."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = Path(os.environ.get('BS_SALIDA', 'salida_local')).resolve()
INITIAL = Path(os.environ.get('BS_INICIALES', 'iniciales')).resolve()
RESULTS = DEST / 'recuperar_celdas'
SEEDS = (42, 123, 2026)


def load(p):
    return json.loads(Path(p).read_bytes())


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(p, data):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
