"""Estima localmente el riesgo de CER superior al 5 % para el OCR de escritorio E6, semilla 42."""
import json, argparse
from pathlib import Path
from PIL import Image,ImageOps
from extraer import load,extract
from puntuar import probabilidad
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Ejecutar sin -O.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo',type=Path,help='Carpeta del software 1.9.1-repro.2 que contiene estudio')
    p.add_argument('foto',type=Path,help='Foto local de la página')
    p.add_argument('--modelo',type=Path,default=Path(__file__).resolve().parent/'resultado/modelo_48.json')
    a=p.parse_args()
    cfg=json.loads(a.modelo.read_text(encoding='utf8'))
    assert cfg['columnas']==['inestabilidad']
    detector, clasificador=load(a.repo)
    with Image.open(a.foto) as img: rgb=ImageOps.exif_transpose(img).convert('RGB')
    features=extract(rgb,detector,clasificador)
    if features['cajas']==0:
        print('Sin celdas detectadas. No se puede estimar el riesgo de forma fiable.')
    else:
        print('Celdas detectadas en la lectura principal:',features['cajas'])
        print('Inestabilidad de la secuencia: %.4f' % features['inestabilidad'])
        print('Probabilidad exploratoria de que el CER de E6 supere el 5 %%: %.1f %%' % (100*probabilidad(cfg,features)))
        print('La estimación corresponde a la alerta de escritorio. El CER real requiere la transcripción de referencia.')
