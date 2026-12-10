"""Evidencia local de relieve y continuidad de renglón para una lectura candidata."""
import cv2
import numpy as np
import tensores_ocr as torch

from lector_claridad import evidence_metadata, inspect_scene
from red_evidencia import Verifier, confidence, patches
from red_zoom import quads


def trained(folder,seeds):
    models = {}
    for seed in seeds:
        net = Verifier().to(memory_format=torch.channels_last).eval()
        net.load_state_dict(torch.load(folder/f'verificador_{seed}.pt',weights_only=True,map_location='cpu'))
        models[f'semilla_{seed}'] = net
    return models


def without_ink(gray):
    pixels = gray.astype(np.float32)
    ground = cv2.GaussianBlur(pixels,(0,0),5.3)
    core = (ground-pixels > 33) & (pixels < 161)
    ink = cv2.dilate(core.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    return cv2.inpaint(gray,ink,3,cv2.INPAINT_TELEA) if ink.any() else gray


def morphology(chips):
    raw = chips[:,0].astype(np.float32)
    clean = chips[:,1].astype(np.float32)
    mid = np.stack([cv2.GaussianBlur(p,(0,0),2.65) for p in clean])
    detail = clean-mid
    power = np.sqrt(np.mean(detail**2,axis=(1,2)))
    dark,bright = np.quantile(detail,[.055,.945],axis=(1,2))
    depth = np.maximum(1.,-dark) / np.maximum(1.,bright)
    stencil = np.abs(raw-clean).mean(axis=(1,2)) / (1.6+power)
    patch_ink = (raw < np.quantile(raw,.70,axis=(1,2))[:,None,None]-31).mean(axis=(1,2))
    return [float(np.log1p(np.median(power))),float(np.median(depth)),float(np.quantile(depth,.80)),
            float(np.median(stencil)),float(np.median(patch_ink)),float(np.quantile(patch_ink,.77))]


def evidence(networks,engine,image,reading,clean=None,stats=None):
    if not reading['celdas']:
        return {}, None
    if clean is None:
        clean = inspect_scene(image)[0]
    rows = reading['renglones']
    pose = np.asarray([c['caja'] for row in rows for c in row],np.float32)
    boxes = pose[np.unique(np.linspace(0,len(pose)-1,min(72,len(pose)),dtype=int))]
    raster = np.stack((image,clean),axis=-1)
    data = patches(raster,quads(boxes))
    p = confidence(networks,data)
    if stats is None:
        stats = evidence_metadata([engine[1]],clean,rows,reading['zoom'])
    n = reading['celdas']
    size = boxes[:,2:]-boxes[:,:2]
    scale = np.median(size,axis=0).clip(1.,None)
    shape = np.median(np.abs(size-scale)/scale,axis=0)
    strong_rows = sum(len(row)>=5 for row in rows)
    edge = np.mean((np.minimum(boxes[:,0],image.shape[1]-boxes[:,2]) < .055*image.shape[1]) |
                   (np.minimum(boxes[:,1],image.shape[0]-boxes[:,3]) < .05*image.shape[0]))
    series = [np.log1p(n),np.log1p(len(rows)),np.log1p(strong_rows),
              stats['pico'],stats['mediana'],stats['media_fuerte'],stats['alineacion_vecinos'],stats['filas_consistentes'],
              stats['peso']/n,float(edge),*shape.tolist(),*morphology(data)]
    return {name:[float(el) for el in series]+np.quantile(probs,[.12,.37,.62,.86]).tolist()+[(probs>.70).mean().item(),(probs<.24).mean().item()]
            for name,probs in p.items() if name != 'evidencia'},stats


def score(vector,params):
    z = np.clip((np.asarray(vector)-params['media'])/params['escala'],-5.0,5.0)
    logit = float(z@np.asarray(params['pesos'])+params['sesgo'])
    return float(1/(1+np.exp(-np.clip(logit,-30.,30.))))
