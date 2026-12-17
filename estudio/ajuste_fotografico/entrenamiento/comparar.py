"""Contrasta 9 modelos TorchScript propios de confianza y los ONNX de la versión archivada.

El lector de modelos solo se invoca tras verificar los SHA-256 del manifiesto.
Para comparar se generan entradas numéricas artificiales. No se necesitan fotografías.
"""
from pathlib import Path
import csv
import hashlib
import io
import sys
from zipfile import ZipFile
from argparse import ArgumentParser
import numpy as np
import onnxruntime as ort
import torch

from red_seis import SixPoints
from red_zoom import CellReader
from preparar import check, table
from rutas import sha


def compare(base, android):
    check(sha(android)=='a960fa44c23303871786fc9fdbcedfdc45c877a657d308b0d963e87396861a59',
          'Se requiere ocr_modelos_19.zip de la versión archivada')
    torch.set_num_threads(1)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    out = csv.writer(sys.stdout,lineterminator=chr(10))
    out.writerow(['etapa','semilla','casos','error_absoluto_maximo','atol','rtol','resultado'])
    with ZipFile(android) as z, torch.inference_mode():
        for r in table('pesos.csv'):
            stage=r['etapa']
            name=r['salida']
            script=base/'recuperar_celdas'/name if stage=='recuperacion' else base/name
            content=z.read(Path(name).stem+'.onnx')
            check(hashlib.sha256(content).hexdigest()==r['sha256_onnx'],'Huellas ONNX distintas')
            raw=script.read_bytes()
            check(hashlib.sha256(raw).hexdigest()==r['sha256_torchscript'],'Huellas TorchScript distintas')
            traced = torch.jit.load(io.BytesIO(raw),map_location='cpu').eval()
            ort_model=ort.InferenceSession(content,options,providers=['CPUExecutionProvider'])
            zoom=stage=='zoom_foto'
            eager=(CellReader() if zoom else SixPoints()).eval()
            eager.load_state_dict(traced.state_dict(),strict=True)
            rng=np.random.default_rng(int(r['semilla']))
            trials=([np.zeros((1,2,48,36),np.uint8), rng.integers(0,256,size=(3,2,48,36),dtype=np.uint8)]
                    if zoom else [np.zeros((1,5,144,144),np.float32),rng.normal(size=(1,5,128,136)).astype(np.float32)])
            peak=0.
            for x in trials:
                reference=traced(torch.from_numpy(x)).numpy()
                direct=eager(torch.from_numpy(x)).numpy()
                y=ort_model.run(None,{ort_model.get_inputs()[0].name:x})[0]
                check(all(np.isfinite(arr).all() for arr in (reference,direct,y)),'Valor no finito')
                for pred in (direct,y):
                    np.testing.assert_allclose(pred,reference,atol=.0006,rtol=.0015)
                    peak=max(peak,float(np.max(np.abs(pred-reference))))
            out.writerow([stage,r['semilla'],len(trials),format(peak,'.9g'),.0006,.0015,'OK'])


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('pesos_torchscript',type=Path)
    p.add_argument('paquete_android',type=Path)
    args=p.parse_args()
    compare(args.pesos_torchscript,args.paquete_android)
