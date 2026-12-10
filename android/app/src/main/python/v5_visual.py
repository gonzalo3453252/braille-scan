"""Obtiene una segunda lectura de los patrones a partir del ONNX Braille Scan V5."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageOps


def nms(boxes,scores,iou):
    area=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
    queue=np.argsort(-scores,kind='stable')
    selected=[]
    while len(queue):
        i=queue[0]
        selected.append(i)
        other=queue[1:]
        overlap=np.prod(np.maximum(0,np.minimum(boxes[i,2:],boxes[other,2:])-np.maximum(boxes[i,:2],boxes[other,:2])),axis=1)
        union=area[i]+area[other]-overlap
        queue=other[overlap/np.maximum(union,1e-9)<iou]
    return np.asarray(selected,dtype=int)


def positions(side):
    ends=max(0,side-512)
    return sorted(set(range(0,ends+1,333))|{ends})


class VisualV5:
    def __init__(self,filename,threads=2):
        from ort_android import Session
        self.runner = Session(filename, 'images', 'output0', fixed_shape=True)
        self.shared = {}

    def cells(self,pixels,width=1536):
        import hashlib
        key = (pixels.shape, hashlib.sha256(pixels.tobytes()).digest(), width)
        if key not in self.shared:
            self.shared[key] = self.infer_cells(pixels, width)
        return self.shared[key].copy()

    def infer_cells(self,pixels,width=1536):
        ih,iw=pixels.shape
        height=max(1,round(ih*width/iw))
        luminance=ImageOps.autocontrast(Image.fromarray(pixels),cutoff=1).resize((width,height),Image.Resampling.LANCZOS)
        gray=np.asarray(luminance)
        found=[]
        for y in positions(height):
            for x in positions(width):
                patch=np.full((512,512),230,np.uint8)
                cropped=gray[y:y+512,x:x+512]
                h,w=cropped.shape
                patch[:h,:w]=cropped
                channel=cv2.resize(patch,(768,768),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255.
                output=self.runner(np.broadcast_to(channel,(1,3,768,768)))
                rows=output[0].T
                labels=np.argmax(rows[:,4:],axis=1)
                values=rows[np.arange(len(rows)),4+labels]
                keep=values>=.105
                pack=rows[keep]
                confidence=values[keep]
                # El detector entrega probabilidades. MLAS puede redondear las más pequeñas bajo cero.
                scores=np.clip(pack[:,4:],0.,1.)
                center=pack[:,:2]/1.5
                half=pack[:,2:4]/3.
                bounds=np.clip(np.c_[center-half,center+half],0,512)
                kept=nms(bounds,confidence,.55)
                bounds,confidence,scores=bounds[kept],confidence[kept],scores[kept]
                admissible=(bounds[:,0]>=2 if x>0 else bounds[:,0]>=0)&(bounds[:,1]>=2 if y>0 else bounds[:,1]>=0)
                admissible &= (bounds[:,2]<w-2 if x+w<width else bounds[:,2]<=w)&(bounds[:,3]<h-2 if y+h<height else bounds[:,3]<=h)
                admissible &= (bounds[:,2]>bounds[:,0])&(bounds[:,3]>bounds[:,1])
                boxes=(bounds[admissible]+[x,y,x,y])*[iw/width,ih/height,iw/width,ih/height]
                found.append(np.c_[boxes,confidence[admissible],scores[admissible]])
        all_rows=np.concatenate(found)
        return all_rows[nms(all_rows[:,:4],all_rows[:,4],.35)].astype(np.float32)

    def alternate_views(self,pixels,native):
        small=self.cells(pixels,1152)
        detailed=pixels if native is None else native
        ratio=np.asarray(pixels.shape[::-1])/detailed.shape[::-1]
        large=self.cells(detailed,1920)
        large[:,:4]*=np.tile(ratio,2)
        turned=self.cells(detailed[::-1,::-1].copy())
        limits=np.tile(detailed.shape[::-1],2)
        turned[:,:4]=(limits-turned[:,(2,3,0,1)])*np.tile(ratio,2)
        patterns=np.arange(1,64)
        reversed_bits=((patterns[:,None]>>np.arange(6))&1)@(1<<np.arange(5,-1,-1))
        turned[:,5:]=turned[:,4+reversed_bits]
        return small,large,turned
