"""Recupera los recursos exactos desde una copia local del proyecto Android."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origen", type=Path, help="Copia Android que contiene los modelos y bibliotecas")
    args = parser.parse_args()
    target = Path(__file__).resolve().parent
    resources = json.loads((target / "recursos_locales.json").read_text(encoding="utf-8"))
    for resource in resources:
        source = args.origen / resource["ruta"]
        if not source.is_file() or source.stat().st_size != resource["bytes"]:
            parser.error(f"Recurso ausente o de tamaño distinto: {source}")
        if sha256(source) != resource["sha256"]:
            parser.error(f"SHA-256 distinto: {source}")
    for resource in resources:
        path = target / resource["ruta"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.origen / resource["ruta"], path)
    print(f"Recursos verificados y copiados: {len(resources)}")


if __name__ == "__main__":
    main()
