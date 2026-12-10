"""Generador determinista de simulaciones de páginas en relieve."""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, __version__ as pillow_version

SEMILLA = 20261208
ANCHO, ALTO = 1056, 1152
MARGEN_X, MARGEN_Y, PASO_CELDA, PASO_RENGLON = 66, 82, 29, 48
GRILLA = (11.5, 12.2)
MAX_CELDAS = 31
CELDA_VACIA = "\u2800"
CONDICIONES = {
    "referencia": {"luz": 1.0, "angulo": 44, "desenfoque": 0.45, "perspectiva": 0, "jpeg": 95},
    "luz_lateral": {"luz": 1.18, "angulo": 145, "desenfoque": 0.45, "perspectiva": 0, "jpeg": 95},
    "luz_baja": {"luz": 0.44, "angulo": 44, "desenfoque": 0.45, "perspectiva": 0, "jpeg": 95},
    "desenfoque": {"luz": 1.0, "angulo": 44, "desenfoque": 2.7, "perspectiva": 0, "jpeg": 95},
    "perspectiva": {"luz": 1.0, "angulo": 44, "desenfoque": 0.45, "perspectiva": 1, "jpeg": 95},
    "compresion": {"luz": 1.0, "angulo": 44, "desenfoque": 0.45, "perspectiva": 0, "jpeg": 22},
    "combo_lateral": {"luz": 0.62, "angulo": 210, "desenfoque": 1.4, "perspectiva": 2, "jpeg": 62},
    "combo_sombra": {"luz": 0.45, "angulo": 328, "desenfoque": 0.95, "perspectiva": 2, "jpeg": 42},
    "combo_foco": {"luz": 0.82, "angulo": 105, "desenfoque": 3.3, "perspectiva": 3, "jpeg": 32},
}
LIMPIO = re.compile(r"^[\u2800-\u283f\s]+$")

def referencia(texto, louis):
    texto = unicodedata.normalize("NFC", texto)
    resultado = subprocess.run([louis, "-f", "unicode.dis,es-g1.ctb"], input=texto + "\n",
                               encoding="utf-8", check=True, capture_output=True)
    if resultado.stderr.strip():
        raise ValueError(resultado.stderr)
    secuencia = resultado.stdout.strip()
    if not LIMPIO.fullmatch(secuencia):
        raise ValueError(f"Salida ajena al braille de seis puntos: {secuencia!r}")
    return secuencia.replace(" ", CELDA_VACIA)

def saltos(secuencia, columnas=MAX_CELDAS):
    resultado = []
    for parrafo in secuencia.splitlines():
        palabras = [x for x in parrafo.split(CELDA_VACIA) if x]
        linea = ""
        for palabra in palabras:
            if len(palabra) > columnas:
                raise ValueError("Palabra demasiado larga para el ancho de la página")
            candidata = f"{linea}{CELDA_VACIA}{palabra}" if linea else palabra
            if len(candidata) > columnas:
                resultado.append(linea)
                linea = palabra
            else:
                linea = candidata
        if linea:
            resultado.append(linea)
    if not resultado or MARGEN_Y + len(resultado)*PASO_RENGLON > ALTO - 62:
        raise ValueError("El texto no cabe en una página; la referencia no se recorta")
    return resultado

def quitar_blancos(frase):
    return "".join(c for c in frase if "\u2801" <= c <= "\u283f")

def comprobar_transcripcion(louis):
    casos = {
        "Mañana, a las 8.": "⠨⠍⠁⠻⠁⠝⠁⠂⠀⠁⠀⠇⠁⠎⠀⠼⠓⠄",
        "mañana: a las 7!": "⠍⠁⠻⠁⠝⠁⠒⠀⠁⠀⠇⠁⠎⠀⠼⠛⠖",
        "¡Sí! ¿Qué tal?": "⠖⠨⠎⠌⠖⠀⠢⠨⠟⠥⠮⠀⠞⠁⠇⠢",
    }
    for texto, orden in casos.items():
        assert referencia(texto, louis) == orden, texto
    assert referencia("man\u0303ana", louis) == referencia("mañana", louis)
    version = subprocess.check_output([louis, "--version"], text=True).splitlines()[0]
    if "3.40.0" not in version:
        raise RuntimeError("La edición publicada del conjunto requiere Liblouis 3.40.0")
    return version

def homografia(origen, destino):
    m, b = [], []
    for (x,y), (u,v) in zip(origen,destino):
        m.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]])
        b.extend([u,v])
    return np.r_[np.linalg.solve(np.array(m), np.array(b)), 1].reshape(3,3)

def proyectar(H, puntos):
    matriz = np.c_[puntos, np.ones(len(puntos))]
    q = matriz @ H.T
    return q[:,:2] / q[:,2:]

def pagina(lineas, semilla, caso, geometria=None):
    if geometria is None:
        geometria = (MARGEN_X, MARGEN_Y, PASO_CELDA, PASO_RENGLON, GRILLA[0], GRILLA[1], 1.)
    margen_x, margen_y, paso_celda, paso_fila, col_punto, fila_punto, escala_punto = geometria
    config = CONDICIONES[caso]
    rng = np.random.default_rng(semilla)
    coords_y = np.linspace(-1, 1, ALTO, dtype=np.float32)[:,None]
    coords_x = np.linspace(-1, 1, ANCHO, dtype=np.float32)[None,:]
    relieve = np.zeros((ALTO, ANCHO), np.float32)
    celdas = []
    tono = float(rng.uniform(203,231))
    radio = float(rng.uniform(3.7,5.2)) * escala_punto
    desplazamiento = float(rng.uniform(-2,2))
    luz = config["luz"]
    sombra = 0 if not caso.startswith("combo") else float(rng.uniform(20,44))
    ruido = rng.normal(0, .70 if not sombra else 1.4, (ALTO, ANCHO)).astype(np.float32)
    textura = (np.sin(coords_x*110+coords_y*21) + np.sin(coords_y*80+coords_x*37))*.21
    gradiente = (tono - (1-luz)*30 + 7.0*coords_x - 6.5*coords_y
                 - sombra/(1+np.exp(-12*(coords_x-.18*coords_y-.05))) + ruido + textura)
    for fila, linea in enumerate(lineas):
        for col, signo in enumerate(linea):
            if signo == CELDA_VACIA:
                continue
            x0 = margen_x + col*paso_celda + desplazamiento
            y0 = margen_y + fila*paso_fila
            patron = ord(signo) & 63
            for bit in range(6):
                if patron & (1<<bit):
                    x = x0 + (bit//3)*col_punto + rng.uniform(-.45,.45)
                    y = y0 + (bit%3)*fila_punto + rng.uniform(-.45,.45)
                    r = radio * rng.uniform(.92,1.08)
                    xa, xb = math.floor(x-3*r), math.ceil(x+3*r+1)
                    ya, yb = math.floor(y-3*r), math.ceil(y+3*r+1)
                    px, py = np.meshgrid(np.arange(xa,xb)-x, np.arange(ya,yb)-y)
                    relieve[ya:yb,xa:xb] += (r*.91*np.exp(-(px*px+py*py)/(1.08*r*r))).astype(np.float32)
            celdas.append({"renglon":fila+1,"columna":col+1,"patron":patron,"braille":signo,
                           "caja":[x0-7,y0-7,x0+col_punto+7,y0+2*fila_punto+7]})
    gy, gx = np.gradient(relieve)
    phi = math.radians(config["angulo"])
    sombreado = luz * (-45*(gx*math.cos(phi)+gy*math.sin(phi))-9*(gx*gx+gy*gy))
    im = Image.fromarray(np.clip(gradiente+sombreado+relieve*.55,0,255).astype(np.uint8), "L")
    esquinas = [[0,0],[ANCHO,0],[ANCHO,ALTO],[0,ALTO]]
    intensidad = config["perspectiva"]
    if intensidad:
        a = intensidad*14
        objetivo = [[1.8*a,.85*a],[ANCHO-.55*a,2.2*a],
                    [ANCHO-2.35*a,ALTO-.56*a],[.50*a,ALTO-1.50*a]]
        H = homografia(esquinas, objetivo)
        inversa = np.linalg.inv(H)
        inversa /= inversa[2,2]
        im = im.transform(im.size, Image.Transform.PERSPECTIVE, inversa.ravel()[:8],
                          Image.Resampling.BICUBIC, fillcolor=144 if intensidad > 1 else 179)
        for c in celdas:
            x0,y0,x1,y1 = c["caja"]
            q = proyectar(H, [[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
            c["caja"] = [*q.min(axis=0), *q.max(axis=0)]
    for c in celdas:
        c["caja"] = [round(float(x),2) for x in c["caja"]]
        x0, y0, x1, y1 = c["caja"]
        assert 0 <= x0 < x1 <= ANCHO and 0 <= y0 < y1 <= ALTO
    return im.filter(ImageFilter.GaussianBlur(config["desenfoque"])), celdas

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def generar(textos, salida, louis):
    version = comprobar_transcripcion(louis)
    with textos.open(encoding="utf-8") as handle:
        items = list(csv.DictReader(handle, delimiter="|"))
    assert len(items) == 66 and len({x["Texto"].casefold() for x in items}) == 66
    indices = list(range(48))
    random.Random(SEMILLA).shuffle(indices)
    ajuste = set(indices[:12])
    imagenes = salida/"imagenes"
    imagenes.mkdir(parents=True, exist_ok=True)
    docs, filas = [], []
    with (salida/"referencias.jsonl").open("w", encoding="utf-8") as anotaciones:
        for i, item in enumerate(items):
            codigo = f"ES-{i+1:03d}"
            corpus = "controlado" if i < 48 else "estres"
            parte = "ajuste" if i in ajuste else "prueba"
            t = item["Texto"]
            traducida = referencia(t,louis)
            lineas = saltos(traducida)
            secuencia = quitar_blancos(traducida)
            assert secuencia and quitar_blancos("\n".join(lineas)) == secuencia
            docs.append({"documento":codigo,"corpus":corpus,"particion":parte,"tema":item["Tema"],
                         "texto":t,"braille":"\n".join(lineas),"n_celdas":len(secuencia)})
            condiciones = list(CONDICIONES)[:6] if i < 48 else list(CONDICIONES)[6:]
            for caso in condiciones:
                relativo = Path("imagenes")/f"{corpus}/{parte}/{codigo}_{caso}.jpg"
                path = salida/relativo
                path.parent.mkdir(parents=True,exist_ok=True)
                im, celdas = pagina(lineas, SEMILLA + (i+1)*7919, caso)
                assert "".join(c["braille"] for c in celdas) == secuencia
                im.save(path, "JPEG", quality=CONDICIONES[caso]["jpeg"], optimize=True)
                fila = {"documento":codigo,"corpus":corpus,"particion":parte,"condicion":caso,
                        "archivo":relativo.as_posix(),"celdas":len(celdas),"ancho":ANCHO,"alto":ALTO,
                        "sha256":sha(path)}
                filas.append(fila)
                j = fila | {"referencia_celdas":secuencia,"anotaciones":celdas}
                anotaciones.write(json.dumps(j,ensure_ascii=False,separators=(",",":"))+"\n")
    with (salida/"manifiesto.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    (salida/"documentos.json").write_text(json.dumps(docs,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (salida/"render.json").write_text(json.dumps({"liblouis":version,"semilla":SEMILLA,"condiciones":CONDICIONES,
        "python":platform.python_version(),"pillow":pillow_version,"numpy":np.__version__,
        "sha256_textos":sha(textos)},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    assert len(filas)==342
    print(f"{len(docs)} documentos, {len(filas)} imágenes, {sum(x['celdas'] for x in filas)} celdas anotadas")
    print("Rango de celdas por documento:",min(x["n_celdas"] for x in docs),max(x["n_celdas"] for x in docs))

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--textos",type=Path,required=True)
    p.add_argument("--salida",type=Path,required=True)
    p.add_argument("--louis",default=os.environ.get("LOU_TRANSLATE","lou_translate"))
    a=p.parse_args()
    generar(a.textos,a.salida,a.louis)
