"""Reúne detecciones independientes y conserva celdas adicionales con respaldo visual."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit

from lector_fotos import flat_rows
from lector_meta5 import result
from reticula import align
from selector_foto import route_probability


SOURCES = ('foto','doble-cara','refuerzo','mapa')
BITS = 1 << np.arange(6)


def cell_array(reading):
    return np.asarray([(*c['caja'],c['confianza'],c['patron']) for row in reading['renglones'] for c in row if c['patron']],
                      dtype=np.float32).reshape(-1,6)


def raw_cells(pools):
    filtered = []
    for i, boxes in enumerate(pools):
        use = (boxes[:,4]>=.29)&(boxes[:,5:].max(axis=1)>=.35)
        current = boxes[use]
        if len(current):
            filtered.append(np.c_[current[:,:5],(current[:,5:]>=.05)@BITS,np.full(len(current),i)])
    return np.concatenate(filtered) if filtered else np.empty((0,7))


def groups(photo, double, reinforced, raw):
    signals = [cell_array(r) for r in (photo,double,reinforced)]
    if not any(len(v) for v in signals):
        return np.empty((0,4)),np.empty((0,4)),np.empty((0,4),dtype=int),np.empty(0),np.ones(2)
    fallback = next(a for a in signals if len(a))
    size = np.maximum([4.,6.],np.median(fallback[:,2:4]-fallback[:,:2],axis=0))
    extra = raw_cells(raw)
    signals.append(extra[:,:6])
    columns = np.repeat(np.arange(len(signals)),[len(a) for a in signals])
    scales = np.r_[np.full(sum(len(a) for a in signals[:3]),-1),extra[:,6]].astype(int)
    boxes = np.concatenate(signals)
    points = (boxes[:,:2]+boxes[:,2:4])*.5
    dimensions = boxes[:,2:4]-boxes[:,:2]
    rank = boxes[:,4] + np.array([.29,.10,.16,0.])[columns]
    # El radio sólo acota la búsqueda; el emparejamiento usa el tamaño local de ambas cajas.
    nearby = cKDTree(points/size).query_ball_point(points/size,1.10)
    unused = np.ones(len(boxes),dtype=bool)
    locations, confidence, patterns, repeats = [],[],[],[]
    for i in np.argsort(-rank,kind='stable'):
        if not unused[i]:
            continue
        ids = np.asarray(nearby[i],dtype=int)
        local = np.maximum(3.,np.minimum(dimensions[ids],dimensions[i]))
        good = np.all(np.abs(points[ids]-points[i]) <= [.58,.47]*local,axis=1)
        group = ids[unused[ids]&good]
        unused[group] = False
        shape = boxes[i,:4]
        strength = np.zeros(4)
        pattern = np.zeros(4,dtype=int)
        for src in range(4):
            part = group[columns[group]==src]
            if len(part):
                best = part[np.argmax(rank[part])]
                strength[src] = boxes[best,4]
                pattern[src] = int(boxes[best,5])
                if src==0:
                    shape = boxes[best,:4]
        locations.append(shape)
        confidence.append(strength)
        patterns.append(pattern)
        repeats.append(len(np.unique(scales[group][scales[group]>=0])))
    return np.asarray(locations),np.asarray(confidence),np.asarray(patterns),np.asarray(repeats),size


def features(boxes, confidence, patterns, repeat, size):
    center = (boxes[:,:2]+boxes[:,2:])*.5
    dimensions = np.maximum(2.,boxes[:,2:]-boxes[:,:2])
    own = confidence>0
    count = own[:,:3].sum(axis=1)
    point_votes = own[:,0].astype(float)+own[:,2]*.85+own[:,1]*.63+(repeat>=2)*.2
    if not len(boxes):
        return np.empty((0,23))
    scaled = center/size
    _, neighbor = cKDTree(scaled).query(scaled,k=min(20,len(center)))
    if neighbor.ndim==1:
        neighbor = neighbor[:,None]
    dx,dy = (abs(center[neighbor]-center[:,None])/dimensions[:,None]).transpose(2,0,1)
    on_line = (dx>.80)&(dx<3.55)&(dy<.29+.15*dx)
    relative = dimensions[neighbor]/dimensions[:,None]
    on_line &= np.all((relative>=.62)&(relative<=1.63),axis=2)
    support = np.minimum(6.,np.sum(on_line*np.minimum(1.35,point_votes[neighbor]),axis=1))/6
    along_cols = (dy>1.05)&(dy<3.60)&(dx<.49)
    adjacent = np.minimum(5.,np.sum(along_cols*np.minimum(1.35,point_votes[neighbor]),axis=1))/5
    anchor = (confidence[:,0]>=.58)
    if bool(anchor.any()):
        near_strong = np.minimum(8.,cKDTree(scaled[anchor]).query(scaled)[0]) / 8
    else:
        near_strong = np.ones(len(scaled))
    agreement = [((patterns[:,a]==patterns[:,b])&own[:,a]&own[:,b]).astype(float) for a,b in ((0,1),(0,2),(1,2),(0,3),(1,3),(2,3))]
    spread = np.clip(np.log(dimensions/size),-1.55,1.55)
    return np.column_stack((confidence,own.astype(float),count/3,repeat/6,support,adjacent,near_strong,
                            spread,*agreement,support*np.maximum(confidence[:,1],confidence[:,2]),repeat*support/6))


def prepare(photo,double,reinforced,raw):
    boxes, confidence, patterns, repeat, size = groups(photo,double,reinforced,raw)
    x = features(boxes,confidence,patterns,repeat,size)
    return boxes,confidence,patterns,x


def probabilities(features_,weight):
    x = np.clip((features_-weight['centro'])/weight['escala'],-7.,7.)
    return expit(x@weight['coeficientes']+weight['sesgo'])


def geometry(predicted, reference_boxes):
    if not len(predicted) or not len(reference_boxes):
        shape = (len(predicted),len(reference_boxes))
        return np.zeros(shape),np.zeros(shape)
    a,b = predicted[:,:4],reference_boxes[:,:4]
    sizes = np.maximum(1.,b[:,2:]-b[:,:2])
    inter = np.prod(np.maximum(0.,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])),axis=-1)
    area_a = np.prod(a[:,2:]-a[:,:2],axis=1)
    area_b = np.prod(sizes,axis=1)
    iou = inter/np.maximum(1.,area_a[:,None]+area_b[None,:]-inter)
    diff = abs((a[:,None,:2]+a[:,None,2:] - b[None,:,:2]-b[None,:,2:])*.5)/sizes[None]
    return iou,np.max(diff,axis=-1)


def page_features(pixels, foto, double, reinforced, prior):
    a,b,c = [cell_array(value) for value in (foto,double,reinforced)]
    counts = [len(x) for x in (a,b,c)]
    r = []
    for first, second in ((a,b),(a,c),(b,c)):
        iou,_ = geometry(first,second)
        valid = iou>=.35
        for axis in (0,1):
            r.append(float(valid.any(axis=axis).mean()) if min(valid.shape) else 0.)
    sizes=[]
    for x in (a,b,c):
        if len(x):
            median = np.median(x[:,2:4]-x[:,:2],axis=0)
            sizes.extend([float(median[0]/pixels.shape[1]),float(median[1]/pixels.shape[0]),float(np.median(x[:,4]))])
        else:
            sizes.extend((0.,0.,0.))
    p = route_probability(pixels,prior)
    return np.r_[p,np.log1p(counts),np.log((counts[0]+9)/(counts[1]+9)),np.log((counts[0]+9)/(counts[2]+9)),r,sizes]


def optical_agreement(optical, references):
    cells=cell_array(optical)
    if not len(cells):
        return 0.
    geometry_matches=np.zeros(len(cells),dtype=bool)
    pattern_matches=np.zeros(len(cells),dtype=bool)
    for view in references:
        comparable=cell_array(view)
        if not len(comparable):
            continue
        iou,delta=geometry(cells,comparable)
        matched=(iou>=.29)&(delta<=.54)
        geometry_matches |= matched.any(axis=1)
        pattern_matches |= (matched&(cells[:,None,5]==comparable[None,:,5])).any(axis=1)
    return float(.47*geometry_matches.mean()+.53*pattern_matches.mean())


def decode(prepared, prediction, options, zoom):
    boxes, confidence, patterns, _ = prepared
    anchored = confidence[:,0]>0
    mask = np.where(anchored,prediction>=options['retener'],prediction>=options['incorporar'])
    mask &= np.any(patterns>0,axis=1)
    scores = np.array([1.13,.74,1.01,.54])*confidence
    candidates = np.arange(1,64)
    votes = ((patterns[:,:,None]==candidates[None,None,:])*scores[:,:,None]).sum(axis=1)
    label = candidates[np.argmax(votes,axis=1)]
    if not options['reclasificar']:
        label = np.where(anchored,patterns[:,0],label)
    signs = np.where((label[:,None]&BITS)>0,1.,-1.)
    accepted = np.c_[boxes[mask],prediction[mask],signs[mask]]
    if options['orden']=='plano':
        rows = flat_rows(accepted,.70)
    else:
        rows,_ = align(accepted,.001,'curva')
    return result(rows,zoom) | {'ruta_seis':'fusion_celdas'}
