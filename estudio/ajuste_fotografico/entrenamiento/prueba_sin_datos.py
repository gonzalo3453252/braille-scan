"""Prueba funcional de una actualización por red con un patrón numérico generado en memoria."""
import torch
import numpy as np
from torch.nn import functional as F
from red_seis import SixPoints
from red_zoom import CellReader
import ajustar_foto as foto
import ajustar_zoom_fotos as zoom
import entrenar_recuperacion as rescate


def test():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    gray=rng.integers(80,200,(225,192),dtype=np.uint8)
    boxes=[[.25,.25,.34,.39,9],[.38,.25,.47,.39,13]]
    row=dict(archivo='numerico',anotaciones=boxes)
    orig=foto.image_and_boxes,rescate.page,zoom.input_pixels
    def make(*_):
        b=np.asarray(boxes,dtype=np.float32)
        limits=b[:,:4]*np.tile(gray.shape[::-1],2)
        q=limits[:,(0,1,2,1,2,3,0,3)].reshape(-1,4,2).astype(np.float32)
        return gray,q,((b[:,4].astype(int)[:,None]>>np.arange(6))&1).astype(np.float32)
    try:
        foto.image_and_boxes=rescate.page=make
        zoom.input_pixels=lambda _: (gray,1)
        for name, fn in [('foto',foto.training_tile),('zoom',zoom.box_pool),('recuperacion',rescate.patch)]:
            inp, expected=fn(row,rng)
            if name=='zoom':
                net=CellReader()
                pred=net(torch.from_numpy(inp))
                loss=F.cross_entropy(pred[:,:64],torch.from_numpy(expected).long())
            else:
                net=SixPoints()
                pred=net(torch.from_numpy(inp).unsqueeze(0))
                assert pred.shape==(1,15,36,36)
                target=torch.from_numpy(expected).unsqueeze(0)
                if name=='foto':
                    loss,_=foto.objective(pred,target)
                else:
                    loss=F.smooth_l1_loss(pred,target)
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            assert torch.isfinite(loss)
            assert any(p.grad is not None and p.grad.abs().max()>0 for p in net.parameters())
            opt.step()
            print(name,'OK',tuple(pred.shape))
    finally:
        foto.image_and_boxes,rescate.page,zoom.input_pixels=orig


if __name__=='__main__':
    test()
