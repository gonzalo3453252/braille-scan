"""Puntuar nuevas páginas con el modelo fijado. No reestima pesos ni umbrales."""
from pathlib import Path
import json, math, csv, argparse
def probabilidad(cfg,row):
    z=cfg['intercepto']
    cols=cfg['columnas']
    for label,mu,s,c in zip(cols,cfg['media'],cfg['escala'],cfg['coeficientes'],strict=True):
        val=float(row[label])
        if not math.isfinite(val):raise ValueError('Valor no finito')
        z+=c*(val-mu)/s
    e=math.exp(-abs(z))
    return 1/(1+e) if z>=0 else e/(1+e)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ['modelo','senales','salida']:ap.add_argument(name,type=Path)
    args=ap.parse_args()
    cfg=json.loads(args.modelo.read_text(encoding='utf8'))
    with args.senales.open(encoding='utf-8-sig') as inp,args.salida.open('w',newline='',encoding='utf8') as out:
        wr=csv.writer(out);wr.writerow(['archivo','prob_CER_superior_5'])
        for row in csv.DictReader(inp):wr.writerow([row['archivo'],probabilidad(cfg,row)])

