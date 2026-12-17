"""Comprueba los ficheros y reproduce la tabla S9 sin datos externos."""
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from resumir import check


def normalizado(archivo):
    return archivo.read_bytes().replace(b'\r\n', b'\n')


def main():
    if not __debug__:
        raise SystemExit("Usar Python sin la opción -O.")
    base = Path(__file__).resolve().parent
    for renglon in (base / 'SHA256.txt').read_text('utf8').splitlines():
        huella, nombre = renglon.split('  ', 1)
        assert sha256(normalizado(base / nombre)).hexdigest() == huella, nombre
    with (base / 'por_foto.csv').open(encoding='utf8', newline='') as f:
        registros = list(csv.DictReader(f))
    assert len(registros) == 400
    iguales = [r['igual_19_archivado'] for r in registros if r['semillas'] == '42+123+2026']
    assert iguales == ['1'] * 100
    with TemporaryDirectory() as tmp:
        carpeta = Path(tmp)
        (carpeta / 'por_foto.csv').write_bytes(normalizado(base / 'por_foto.csv'))
        check(carpeta)
        for nombre in ('resultados.csv', 'contrastes.csv'):
            assert normalizado(carpeta / nombre) == normalizado(base / nombre), nombre
    print('Tabla S9 verificada. 400 lecturas, 8 configuraciones y 6 contrastes.')


if __name__ == '__main__':
    main()
