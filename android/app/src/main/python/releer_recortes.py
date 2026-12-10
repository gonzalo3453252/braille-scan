"""Reclasifica a mayor resolución y revisa huecos con evidencia de la celda."""
import numpy as np
import tensores_ocr as torch

from lector_meta5 import result
from red_zoom import CellReader, crop, predict_crops
from reticula_zoom import layout


CROP_ROUTES = ('reclasificar', 'revisar_huecos', 'reticula_estricta')


def load_crops(path,seeds):
    models={}
    for seed in seeds:
        model=CellReader().to(memory_format=torch.channels_last).eval()
        model.load_state_dict(torch.load(path/f'recorte_{seed}.pt',map_location='cpu',weights_only=True))
        models[f'semilla_{seed}']=model
    return models


def zoomed(networks, page, positions, individual):
    delta=.056*(positions[:,1:2]-positions[:,:1])+.049*(positions[:,3:4]-positions[:,:1])
    grid=np.concatenate((positions,positions+delta,positions-delta))
    patches=crop(page,grid)
    guesses={label:predict_crops(network,patches).reshape(3,len(positions),64).mean(axis=0) for label,network in networks.items()}
    return {'conjunto':np.mean(list(guesses.values()),axis=0),**(guesses if individual else {})}


def reread(meta, boxes, probabilities, method):
    patterns=np.argmax(probabilities[:,1:],axis=1)+1
    strongest=probabilities[np.arange(len(patterns)),patterns]
    index=0
    rows,certainty=[],[]
    for line in meta:
        row=[]
        anchors=sum(cell is not None for cell,_ in line)
        for old,kind in line:
            i=index
            index+=1
            if old is None:
                floor=.94 if kind=='borde' else (.81 if method=='reticula_estricta' else .68)
                if anchors>=5 and strongest[i]>=floor and probabilities[i,0] < .12:
                    row.append({'patron':int(patterns[i]),'caja':boxes[i].tolist(),'confianza':float(strongest[i])})
                    certainty.append(strongest[i])
                continue
            if method!='reclasificar' and probabilities[i,0]>.87 and (old['confianza']<.83 or method=='reticula_estricta'):
                continue
            change = (strongest[i]>=.56 and strongest[i]>=1.72*probabilities[i,old['patron']] and
                      strongest[i]>1.10*probabilities[i,0])
            row.append(old|{'patron':int(patterns[i])} if change else old)
            certainty.append(probabilities[i,row[-1]['patron']])
        if row:
            rows.append(row)
    return rows, float(np.median(certainty)) if certainty else 0.


def zoom_alternatives(models, raw, clean, prior, individual):
    values={'conjunto':{}}|({key:{} for key in models} if individual else {})
    source=np.stack((raw,clean),axis=-1)
    for with_grid,methods in ((False,('reclasificar',)),(True,('revisar_huecos','reticula_estricta'))):
        meta,positions=layout(prior['renglones'],raw.shape,with_grid)
        if not len(positions):
            continue
        estimates=zoomed(models,source,positions,individual)
        boxes=np.c_[positions.min(axis=1),positions.max(axis=1)]
        for name,pred in estimates.items():
            for method in methods:
                lines,mass=reread(meta,boxes,pred,method)
                values[name][method]=result(lines,prior['zoom']) | {'ruta_seis':method,'confianza_seis':mass}
    return values
