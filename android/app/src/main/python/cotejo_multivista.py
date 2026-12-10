"""Confirma celdas con vistas ópticas a distintas escalas y recortes nativos."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import softmax

from fusion_celdas import BITS,cell_array,probabilities
from lector_fotos import flat_rows
from lector_meta5 import result
from polaridad import optics,screen
from red_zoom import crop,quads
from releer_recortes import zoomed
from relectura_estructurada import alignment,ribbons
from zoom_fotos import zoom_image


def candidate_boxes(primary,witnesses,views):
    optical=[view[view[:,4]>=.15,:5] for view in views]
    proposals=np.concatenate([primary[:,:5],*[v[:,:5] for v in witnesses],*optical])
    center,size=ribbons(proposals[:,:4])
    typical=np.median(size[:len(primary)],axis=0)
    nearby=cKDTree(center/typical).query_ball_point(center/typical,.90)
    origin=np.repeat(np.arange(1+len(witnesses)+len(views)),[len(primary),*[len(x) for x in witnesses],
                                                            *[len(x) for x in optical]])
    confidence=proposals[:,4]+np.where(origin==0,2.,np.where(origin<=len(witnesses),.20,0.))
    seen=np.zeros(len(proposals),dtype=bool)
    accepted=[]
    for index in np.argsort(-confidence,kind='stable'):
        if seen[index]:
            continue
        proposed=np.asarray(nearby[index])
        local=np.minimum(size[proposed],size[index])
        near=np.all(abs(center[proposed]-center[index])<local*[.52,.43],axis=1)
        seen[proposed[near]]=True
        accepted.append(index)
    return proposals[accepted,:4],origin[accepted]==0


def box_distributions(boxes,sources,views):
    total=len(boxes)
    neural=[]
    for source in sources:
        positions,ok=alignment(boxes,source)
        votes=np.zeros((total,64),dtype=np.float32)
        votes[ok,source[positions[ok],5].astype(int)]=np.clip(source[positions[ok],4],.18,1.)
        neural.append(votes)
    optical=[]
    centers=[]
    for view in views:
        positions,ok=alignment(boxes,view)
        votes=np.zeros((total,64),dtype=np.float32)
        strengths=view[positions[ok],5:]
        peaks=np.maximum(.025,strengths.max(axis=1,keepdims=True))
        votes[ok,1:]=np.sqrt(strengths/peaks)*peaks**.48
        optical.append(votes)
        matched=boxes.copy()
        matched[ok]=view[positions[ok],:4]
        centers.append(matched)
    return np.stack(neural),np.stack(optical),np.stack(centers)


def geometry_support(boxes,primary):
    center,size=ribbons(boxes)
    typical=np.median(size[primary],axis=0)
    strong=center[primary]
    _,peer=cKDTree(strong/typical).query(center/typical,k=min(14,len(strong)))
    peer=peer.reshape(len(boxes),-1)
    dx,dy=np.moveaxis((strong[peer]-center[:,None])/typical,2,0)
    along=(abs(dx)>.75)&(abs(dx)<4.7)&(abs(dy)<.28+.105*abs(dx))
    both=(along&(dx<0)).any(axis=1)&(along&(dx>0)).any(axis=1)
    return along.sum(axis=1),both,size/typical


def relief_likelihood(raster,positions,patch,neural,optical,primary):
    measured=patch[:,1:].argmax(axis=1)+1
    voting=optical[:,:,1:].argmax(axis=2)+1
    mass=np.max(optical[:,:,1:],axis=2)
    agree=((voting==measured[None,:])&(mass>.44)).sum(axis=0)
    n=len(positions)
    expected=(measured[:,None]&BITS)>0
    trustworthy=primary&(agree>=2)&(neural[0].argmax(axis=1)==measured)
    trustworthy &= patch[np.arange(n),measured]>=.77
    if trustworthy.sum()<24:
        return np.zeros_like(patch)
    raw=crop(raster,positions)[:,0].astype(np.float32)
    around=[]
    for x in (11,24):
        for y in (11,24,36):
            block=raw[:,y-5:y+6,x-5:x+6]
            compact=block[:,1:10:2,1:10:2]
            around.append((compact-block.mean(axis=(1,2),keepdims=True)).reshape(n,25))
    features=np.stack(around,axis=1)
    variation=np.sqrt(np.mean(features**2,axis=(1,2),keepdims=True)+2.)
    features=np.clip(features/variation,-3.,3.)
    trusted=np.flatnonzero(trustworthy)
    train=trusted[np.arange(len(trusted))%4!=0]
    check=trusted[np.arange(len(trusted))%4==0]
    if min(int(expected[train].sum()),int((~expected[train]).sum()))<12:
        return np.zeros_like(patch)

    def plane(ids):
        x=features[ids]
        dots=expected[ids]
        present,absent=x[dots],x[~dots]
        strong,weak=present.mean(axis=0),absent.mean(axis=0)
        p,q=present-strong,absent-weak
        cov=(p.T@p+q.T@q)/(len(p)+len(q))
        direction=np.linalg.solve(cov+.24*np.eye(cov.shape[0]),strong-weak)
        return direction,(strong+weak)@direction*.5

    axis,intercept=plane(train)
    agreement=((features[check]@axis>intercept)==expected[check]).mean()
    if agreement<.77:
        return np.zeros_like(patch)
    axis,intercept=plane(trusted)
    logit=np.clip(features@axis-intercept,-5.,5.)
    patterns=(np.arange(64)[:,None]&BITS)>0
    return np.sqrt(softmax(logit@patterns.T,axis=1)).astype(np.float32)


def prepare(pixels,native,baseline,witnesses,views,zoom_models):
    current=cell_array(baseline)
    if len(current)<8:
        return None
    witness=[cell_array(r) for r in witnesses]
    boxes,primary=candidate_boxes(current,witness,views)
    neural,optical,matched=box_distributions(boxes,[current,*witness],views)
    weights=np.max(optical,axis=-1)
    coordinates=(boxes+np.sum(matched*weights[:,:,None],axis=0))/(1+weights.sum(axis=0)[:,None])
    raster=pixels if native is None else native
    expansion=np.tile(np.asarray(raster.shape[::-1])/pixels.shape[::-1],2)
    pixels_zoom=zoom_image(raster)
    positions=quads((coordinates*expansion).astype(np.float32))
    stats=zoomed(zoom_models,pixels_zoom,positions,False)['conjunto']
    relief=relief_likelihood(pixels_zoom,positions,stats,neural,optical,primary)
    support,bilateral,relative=geometry_support(coordinates,primary)
    original=neural[0,:,1:].argmax(axis=1)+1
    return {'boxes':boxes,'positions':coordinates,'primary':primary,'neural':neural,'optical':optical,
            'patch':stats,'relieve':relief,'neighbors':support,'bilateral':bilateral,'size':relative,'original':original}


def hypotheses(frame,option):
    patch=np.sqrt(frame['patch'])
    optical=frame['optical']
    main,photo,double,reinforced=frame['neural']
    strongest=np.max(optical[:, :, 1:],axis=-1)
    support=(strongest>.41).sum(axis=0)
    optical_vote=(optical[0]+optical[1]+optical[2]+.47*optical[3])/2.8
    consensus=optical_vote*option['optica']+patch*option['recorte']
    consensus+=main*option['previa']+.34*photo+.31*double+.41*reinforced
    consensus+=option.get('relieve',0.)*frame['relieve']
    if option.get('pesos_patron'):
        fitted=np.tensordot(pattern_features(frame),np.asarray(option['pesos_patron'],dtype=np.float32),axes=(2,0))
        consensus=(1-option['cotejo'])*consensus+option['cotejo']*fitted
    patterns=consensus[:,1:].argmax(axis=1)+1
    patch_class=patch[:,1:].argmax(axis=1)+1
    optical_class=optical[:,:,1:].argmax(axis=2)+1
    vote=((optical_class==patterns[None,:])&(strongest>.38)).sum(axis=0)
    index=np.arange(len(patterns))
    margin=consensus[index,patterns]-consensus[index,frame['original']]
    patterns=np.where(frame['primary']&(margin<option['margen']),frame['original'],patterns)
    certainty=frame['patch'][index,patterns]
    return patterns,certainty,vote,support,patch_class,strongest.max(axis=0)


def pattern_features(frame):
    patch=np.sqrt(frame['patch'])
    voices=np.concatenate((frame['neural'],frame['optical'],patch[None],frame['relieve'][None]),axis=0)
    agree=np.sum(voices>.35,axis=0)
    geometric=frame['primary'][:,None]
    return np.moveaxis(np.concatenate((voices,patch[None]*geometric,patch[None]*(agree>=3),
                                       (agree[None]/voices.shape[0]).astype(np.float32)),axis=0),0,-1)


def detection_features(frame):
    optical=frame['optical'][:,:,1:].max(axis=2)
    neural=frame['neural'][:,:,1:].max(axis=2)
    dots=frame['patch'][:,1:]
    coverage=(optical>.32).sum(axis=0)
    agreement=(np.sum(frame['optical']>.32,axis=0)).max(axis=1)
    return np.column_stack((frame['primary'],frame['neighbors'],frame['bilateral'],np.log(frame['size']),
                            np.abs(np.log(frame['size'])),neural[1:].T,optical.T,coverage,agreement,
                            frame['patch'][:,0],dots.max(axis=1),frame['relieve'][:,1:].max(axis=1),
                            optical.max(axis=0)*dots.max(axis=1)))


def keep_rows(baseline,frame,patterns,recover,confidence):
    occupied=cell_array(baseline)
    primary=frame['primary']
    nearest,aligned=alignment(occupied,frame['boxes'][primary])
    updated=occupied[:,5].astype(int)
    updated[aligned]=patterns[primary][nearest[aligned]]
    replacement=iter(updated.tolist())
    rows=[[cell|{'patron':next(replacement)} if cell['patron'] else cell for cell in row] for row in baseline['renglones']]
    if not recover.any():
        return rows,0
    height=np.median(occupied[:,3]-occupied[:,1])
    anchors=[]
    for row in rows:
        boxes=np.asarray([cell['caja'] for cell in row if cell['patron']]).reshape(-1,4)
        coords=(boxes[:,:2]+boxes[:,2:4])*.5
        anchors.append(coords[np.argsort(coords[:,0])])
    edges=frame['positions'][recover]
    added=0
    overlap=alignment(edges,occupied)[1]
    for box,pattern,probability,duplicate in zip(edges,patterns[recover],confidence[recover],overlap,strict=True):
        if duplicate:
            continue
        x,y=(box[:2]+box[2:4])*.5
        sizes=box[2:4]-box[:2]
        possible=[]
        for i,coords in enumerate(anchors):
            if len(coords)<3 or not (coords[0,0]<x<coords[-1,0]):
                continue
            ion=np.searchsorted(coords[:,0],x)
            left,right=coords[ion-1:ion+1]
            pitch=(right[0]-left[0])/sizes[0]
            if pitch<1.72 or pitch>5.5 or min(x-left[0],right[0]-x)<.72*sizes[0]:
                continue
            predicted=np.interp(x,(left[0],right[0]),(left[1],right[1]))
            if (dy:=abs(y-predicted))<=.27*height:
                possible.append((dy,i))
        if not possible:
            continue
        row=rows[min(possible)[1]]
        at=next((i for i,c in enumerate(row) if .5*(c['caja'][0]+c['caja'][2])>x),len(row))
        row.insert(at,{'caja':box.tolist(),'patron':int(pattern),'confianza':float(max(.52,probability))})
        added+=1
    return rows,added


def refine(frame,option,baseline,pixels=None,polar=None):
    if frame is None or not option:
        return baseline
    patterns,confidence,votes,support,patch_class,visual=hypotheses(frame,option)
    is_old=frame['primary']
    strong=(votes>=option['vistas'])&((confidence>=option['alta'])|((support>=3)&(visual>=.64)))
    local=(frame['neighbors']>=2)&(confidence>=option['local'])&(patch_class==patterns)&(votes>=1)
    plausible=(abs(np.log(frame['size']))<.51).all(axis=1)&(frame['patch'][:,0]<.44)
    recover=(strong|local)&plausible
    reject=(support<=1)&(frame['patch'][:,0]>option['vacio'])
    reject &= frame['neural'][1:, :, 1:].max(axis=2).max(axis=0)<.66
    use=np.where(is_old,~reject,recover)
    if option.get('modelo_presencia'):
        evidence=probabilities(detection_features(frame),option['modelo_presencia'])
        use=np.where(is_old,~reject|(evidence>=option['retener']),
                    (recover&(evidence>=.43))|(plausible&(evidence>=option['admitir'])))
    if option.get('solo_patrones'):
        use=is_old
    if option.get('conservar_renglones'):
        lines,incorporated=keep_rows(baseline,frame,patterns,use&~is_old,confidence)
        if polar and incorporated:
            lines=screen(lines,optics(pixels,lines),polar)
        return result(lines,baseline['zoom'])|{'ruta_seis':'cotejo_multivista','celdas_multivista':incorporated}
    moved=frame['boxes']*(1-option['mover'])+frame['positions']*option['mover']
    quality=np.where(is_old,.88,np.maximum(.52,confidence))
    detected=np.c_[moved,quality,np.where((patterns[:,None]&BITS)>0,1.,-1.)][use]
    lines=flat_rows(detected,option['orden'])
    if polar:
        lines=screen(lines,optics(pixels,lines),polar)
    return result(lines,baseline['zoom'])|{'ruta_seis':'cotejo_multivista','celdas_multivista':int((use&~is_old).sum())}
