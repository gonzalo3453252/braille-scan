"""Revisa propuestas omitidas con tres lectores de recorte y geometría de fila."""
import numpy as np

from fusion_celdas import cell_array,probabilities
from geometria_renglones import filter_new
from lector_meta5 import result
from red_zoom import quads
from releer_recortes import zoomed
from relectura_estructurada import alignment,ribbons
from reticula import coordinates,row_groups
from reticula_zoom import layout as grid_layout
from zoom_fotos import zoom_image


def row_slots(baseline,boxes):
    centers,size=ribbons(boxes)
    anchors=cell_array(baseline)
    pitch=np.median(anchors[:,2:4]-anchors[:,:2],axis=0)
    space=np.full((len(boxes),4),3.,dtype=np.float32)
    chosen=np.full(len(boxes),-1,dtype=int)
    for index,line in enumerate(baseline['renglones']):
        cells=np.asarray([c['caja'] for c in line if c['patron']],np.float32).reshape(-1,4)
        if len(cells)<3:
            continue
        points,_=ribbons(cells)
        x,y=points[np.argsort(points[:,0])].T
        gaps=np.diff(x)
        adjacent=gaps[(gaps>=.72*pitch[0])&(gaps<=1.70*pitch[0])]
        use_pitch=np.median(adjacent) if len(adjacent)>=2 else 1.10*pitch[0]
        if use_pitch<=0:
            continue
        propose_x,propose_y=centers.T
        shift=np.searchsorted(x,propose_x)
        left=np.clip(shift-1,0,len(x)-2)
        right=left+1
        dx=np.maximum(.16*pitch[0],x[right]-x[left])
        gradient=np.clip((y[right]-y[left])/dx,-.45,.45)
        y_est=y[left]+gradient*(propose_x-x[left])
        gap=np.minimum(abs(propose_x-x[left]),abs(propose_x-x[right]))/use_pitch
        regularity=abs(gap-np.rint(gap))
        outside=np.maximum(0.,np.maximum(x[0]-propose_x,propose_x-x[-1]))/use_pitch
        dy=abs(propose_y-y_est)/np.maximum(pitch[1],size[:,1]*.70)
        quality=dy+.17*regularity+.09*outside
        plausible=(outside<=2.55)&(dy<=.58)&(gap>=.62)&(quality<space[:,0])
        chosen[plausible]=index
        space[plausible]=np.c_[quality,dy,regularity,outside][plausible]
    return chosen,space


def missing_lines(baseline,frame,available,slots,layout):
    selected=np.flatnonzero(available&(slots<0)&(frame['strength']>.38))
    if len(selected)<3:
        return slots,layout
    anchors=cell_array(baseline)
    geometry=np.c_[anchors[:,:4],np.full(len(anchors),.86),np.ones((len(anchors),6))]
    _,width,height,projection=coordinates(geometry)
    xyz,_=ribbons(frame['mean'][selected])
    if projection is None:
        levels=xyz[:,1]
    else:
        origin,span,coeff=projection
        x,y=(xyz-origin).T
        levels=(y-coeff[0]*x-.5*coeff[1]*x**2/span[0])/np.clip(1+coeff[2]*x/span[1],.58,1.53)
    for i,block in enumerate(row_groups(levels,.70*height)):
        if len(block)<3:
            continue
        group=np.asarray(block)
        x=np.sort(xyz[group,0])
        vertical=abs(levels[group]-np.median(levels[group]))/height
        differences=np.diff(x)/width
        if np.sum((differences>=.76)&(differences<=3.3))<2 or np.median(vertical)>.22:
            continue
        ready=selected[group[vertical<=.27]]
        if len(ready)<3:
            continue
        slots[ready]=len(baseline['renglones'])+i
        residual=vertical[vertical<=.27]
        layout[ready]=np.c_[residual+.12,residual,np.zeros(len(ready)),np.ones(len(ready))]
    return slots,layout


def prepare_rescue(baseline,frame,image,native,models,grid=False):
    if frame is None or baseline['celdas']<12:
        return None
    baseline_cells=cell_array(baseline)
    _,matched=alignment(frame['boxes'],baseline_cells)
    slots,layout=row_slots(baseline,frame['mean'])
    if grid:
        slots,layout=missing_lines(baseline,frame,~matched,slots,layout)
    proposals=np.flatnonzero((~matched)&(slots>=0))
    before=frame['boxes'][proposals]
    proposals_boxes=frame['mean'][proposals]
    directions=quads(proposals_boxes.astype(np.float32) if grid else proposals_boxes)
    prior=frame['labels'][proposals]
    evidence=frame['presence'][proposals]
    rows=slots[proposals]
    spacing=layout[proposals]
    extra_flags=np.zeros(len(proposals),dtype=bool)
    if grid:
        glossary,placements=grid_layout(baseline['renglones'],image.shape,True)
        gaps=np.asarray([kind=='hueco' for row in glossary for _,kind in row],dtype=bool)
        missing=placements[gaps]
        boxes=np.c_[missing.min(axis=1),missing.max(axis=1)]
        unoccupied=~alignment(boxes,frame['boxes'])[1]
        potential,features=row_slots(baseline,boxes)
        use=unoccupied&(potential>=0)
        extra=boxes[use]
        if len(extra):
            before=np.concatenate((before,extra))
            proposals_boxes=np.concatenate((proposals_boxes,extra))
            directions=np.concatenate((directions,missing[use]))
            prior=np.r_[prior,np.zeros(len(extra),dtype=int)]
            evidence=np.concatenate((evidence,np.zeros((len(extra),evidence.shape[1]))))
            rows=np.r_[rows,potential[use]]
            spacing=np.concatenate((spacing,features[use]))
            extra_flags=np.r_[extra_flags,np.ones(len(extra),dtype=bool)]
    count=len(proposals_boxes)
    if not count:
        return None
    raster=image if native is None else native
    ratio=np.tile(np.asarray(raster.shape[::-1])/image.shape[::-1],2)
    raw=zoom_image(raster)
    placements=np.concatenate(((directions*ratio[:2]).astype(np.float32),
                               quads((before*ratio).astype(np.float32))))
    readings=zoomed(models,raw,placements,True)
    estimates=np.stack([readings[k] for k in models]).reshape(len(models),2,count,64).mean(axis=1)
    average=estimates.mean(axis=0)
    scores=average[:,1:].copy()
    indexes=np.arange(count)
    scores[indexes,np.maximum(0,prior-1)]+=.13*(prior>0)
    recognised=scores.argmax(axis=1)+1
    likelihood=average[indexes,recognised]
    rank=np.sort(average[:,1:],axis=1)
    votes=(estimates[:,:,1:].argmax(axis=2)+1==recognised[None,:]).mean(axis=0)
    upper=estimates[:,indexes,recognised]
    features=np.column_stack((evidence,spacing,likelihood,
                              average[:,0],rank[:,-1]-rank[:,-2],upper.min(axis=0),upper.max(axis=0),votes,
                              prior==recognised,likelihood*(1-spacing[:,1])))
    if grid:
        features=np.column_stack((features,extra_flags,extra_flags*likelihood,rows>=len(baseline['renglones'])))
    return {'boxes':proposals_boxes,'patron':recognised,'rasgos':features,'renglon':rows,
            'seguridad':likelihood,'orden':spacing}


def recover(baseline,evidence,policy,pixels,polar):
    if evidence is None or not policy:
        return baseline
    probability=probabilities(evidence['rasgos'],policy['modelo'])
    dy=evidence['orden'][:,1]
    fresh=evidence['renglon']>=len(baseline['renglones'])
    edge=np.where(fresh,policy.get('umbral_filas',policy['bordes']),policy['bordes'])
    passes=(probability>=policy['umbral'])&(dy<=policy['altura'])&(evidence['seguridad']>=policy['patron'])
    passes &= (evidence['orden'][:,3]<=.15)|(probability>=edge)
    indices=np.flatnonzero(passes)
    if not len(indices):
        return baseline
    boxes=evidence['boxes']
    centers,_=ribbons(boxes)
    original=cell_array(baseline)
    width=float(np.median(original[:,2]-original[:,0]))
    rows=[list(row) for row in baseline['renglones']]
    length=len(rows)
    extra_rows={}
    selected=[]
    for i in indices[np.argsort(-probability[indices],kind='stable')]:
        row=int(evidence['renglon'][i])
        x=float(centers[i,0])
        if any(r==row and abs(previous-x)<.66*width for r,previous in selected):
            continue
        cell={'caja':boxes[i].tolist(),'patron':int(evidence['patron'][i]),'confianza':float(probability[i])}
        landing=rows[row] if row<length else extra_rows.setdefault(row,[])
        insertion=next((j for j,c in enumerate(landing) if .5*(c['caja'][0]+c['caja'][2])>x),len(landing))
        landing.insert(insertion,cell)
        selected.append((row,x))
    for new_line in extra_rows.values():
        if len(new_line)<3:
            continue
        level=np.median([.5*(c['caja'][1]+c['caja'][3]) for c in new_line])
        place=next((j for j,line in enumerate(rows) if np.median([.5*(c['caja'][1]+c['caja'][3]) for c in line])>level),len(rows))
        rows.insert(place,new_line)
    if polar:
        protected={tuple(c['caja']) for row in baseline['renglones'] for c in row}
        rows=filter_new(rows,pixels,polar,protected)
    count=sum(bool(c['patron']) for row in rows for c in row)-len(original)
    if count<policy.get('minimo_rescate',0):
        return baseline
    return result(rows,baseline['zoom'])|{'ruta_seis':'rescate_local',
                                          'recuperadas_en_recorte':count}
