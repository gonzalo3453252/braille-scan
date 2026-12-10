"""Confirma cada celda en la retícula y en recortes con distinta posición."""
import numpy as np
from scipy.spatial import cKDTree

from fusion_celdas import BITS,cell_array,probabilities
from lector_meta5 import result
from red_zoom import quads
from releer_recortes import zoomed
from relectura_estructurada import alignment,ribbons
from reticula_zoom import layout
from zoom_fotos import zoom_image


def recrops(base,image,native,models):
    cells=cell_array(base)
    clean=[[cell for cell in row if cell['patron']] for row in base['renglones']]
    rows=[row for row in clean if row]
    positions=quads(cells[:,:4]); adjusted=positions.copy()
    by_box={tuple(cell['caja']):i for i,cell in enumerate(c for row in rows for c in row)}
    estimates,registered=layout(rows,image.shape,True)
    for (original,kind),location in zip((pair for line in estimates for pair in line),registered,strict=True):
        if kind=='centro':
            adjusted[by_box[tuple(original['caja'])]]=location
    source=image if native is None else native
    scale=np.asarray(source.shape[::-1])/image.shape[::-1]
    joined=np.concatenate((positions,adjusted))
    scores=zoomed(models,zoom_image(source),(joined*scale).astype(np.float32),True)
    return {name:array.reshape(2,len(cells),64) for name,array in scores.items()},adjusted.mean(axis=1)


def witnesses(boxes,views):
    markings=[]; weights=[]
    for view in views:
        index,valid=alignment(boxes,view)
        mask=np.zeros(len(boxes),int); strength=np.zeros(len(boxes))
        mask[valid]=view[index[valid],5].astype(int)
        strength[valid]=view[index[valid],4]
        markings.append(mask); weights.append(strength)
    return np.stack(markings,axis=1),np.stack(weights,axis=1)


def evidence(base,protected,views,view_scores,grids,seed):
    cells=cell_array(base)
    n=len(cells)
    positions,sizes=ribbons(cells)
    document=np.maximum(2.,np.median(sizes,axis=0))
    normalized=positions/document
    distance,index=cKDTree(normalized).query(normalized,k=min(n,6))
    length=np.repeat([sum(bool(c['patron']) for c in row) for row in base['renglones']],
                     [sum(bool(c['patron']) for c in row) for row in base['renglones']])
    other=(normalized[index[:,1:]]-normalized[:,None,:])
    neighbors=((abs(other[:,:,1])<=.34)&(abs(other[:,:,0])>.56)&(abs(other[:,:,0])<3.1)).sum(axis=1)
    raw_shift=abs(grids-positions)/document
    masks,claims=witnesses(cells,views)
    strong=claims>.22
    individual=np.stack([view_scores[k] for k in ('42','123','2026')]) if seed=='conjunto' else view_scores[seed][None,:]
    direct,rectified=individual.mean(axis=0)
    vision=np.maximum(direct,rectified)
    baseline=cells[:,5].astype(int)
    items=np.arange(n)
    hold=~alignment(cells,cell_array(protected))[1]
    against=np.log(np.maximum(.04,sizes/document))
    local=np.column_stack((cells[:,4],np.log1p(length),neighbors,distance[:,1],strong.mean(axis=1),
                           claims.mean(axis=1),against,raw_shift,hold,vision[:,0],direct[:,0],rectified[:,0],
                           vision[:,1:].max(axis=1),vision[items,baseline]))
    # Only propose masks supported by an independent view or by the recropped cell.
    proposals=np.column_stack((baseline,direct[:,1:].argmax(axis=1)+1,rectified[:,1:].argmax(axis=1)+1,masks))
    new=np.sort(proposals,axis=1)
    allowed=(new>0)&np.column_stack((np.ones(n,bool),new[:,1:]!=new[:,:-1]))
    cell,col=np.nonzero(allowed)
    codes=new[cell,col]
    prior=baseline[cell]
    direct_support=direct[cell,codes]
    rectified_support=rectified[cell,codes]
    seeing=masks[cell]==codes[:,None]
    positive=np.bitwise_and(codes[:,None],BITS)>0
    previous=np.bitwise_and(prior[:,None],BITS)>0
    features=np.column_stack((local[cell],prior==codes,positive.sum(axis=1),previous.sum(axis=1),
                              (positive!=previous).sum(axis=1),direct_support,rectified_support,
                              direct_support-direct[cell,prior],rectified_support-rectified[cell,prior],
                              (individual[:,:,cell,codes].max(axis=1)>.33).mean(axis=0),
                              seeing.mean(axis=1),(seeing*claims[cell]).sum(axis=1),
                              codes==(prior>>1),codes==((prior&27)<<1),
                              codes==(((prior&7)<<3)|(prior>>3))))
    return cell,codes,features,local,hold,baseline


def decide(prepared,models):
    cell,labels,features,local,_,baseline=prepared
    probability=probabilities(features,models['patrones'])
    original=np.zeros(len(baseline)); original[cell[labels==baseline[cell]]]=probability[labels==baseline[cell]]
    order=np.lexsort((probability,cell))
    end=np.r_[cell[order][1:]!=cell[order][:-1],True]
    best=order[end]
    return labels[best],probability[best],original,probabilities(local,models['presencia'])


def chosen_patterns(prepared,decisions,rule):
    cell,labels,features,local,protect,original=prepared
    pattern,winner,base,presence=decisions
    edit=(winner>=rule['patron'])&(winner-base>=rule['ventaja'])
    if rule.get('anclar'):
        edit&=~protect
    if 'maximo_patron_anterior' in rule:
        edit&=local[:,14]<=rule['maximo_patron_anterior']
    if rule.get('testigo_del_patron'):
        agrees=np.zeros(len(original),bool)
        winning=labels==pattern[cell]
        agrees[cell[winning]]=features[winning,24]>0.
        edit&=agrees
    final=np.where(edit,pattern,original)
    delete=(~protect)&(presence<rule['retener'])&(local[:,4]<rule['apoyo'])
    return np.where(delete,0,final)


def review(base,prepared,parameters):
    if prepared is None or not parameters:
        return base
    final=chosen_patterns(prepared,decide(prepared,parameters),parameters)
    if np.array_equal(final,prepared[-1]):
        return base
    choices=iter(final)
    rows=[]
    for line in base['renglones']:
        row=[]
        for cell in line:
            if not cell['patron']:
                row.append(cell)
            elif (mask:=int(next(choices))):
                row.append(cell|{'patron':mask})
        if any(cell['patron'] for cell in row):
            rows.append(row)
    return base|result(rows,base['zoom'] or 1.)|{'revision_de_celdas':True}
