"""Supresión selectiva de tramas periódicas y realce de relieve tenue."""
import numpy as np
from PIL import Image
from scipy import fft
from scipy.ndimage import gaussian_filter, maximum_filter

def limpiar_trama(foto):
    gris = np.asarray(foto.convert("L"), dtype=np.float32)
    alto, ancho = gris.shape
    fy, fx = np.ogrid[-(alto//2):alto-alto//2, -(ancho//2):ancho-ancho//2]
    radio = np.hypot(fx / ancho, fy / alto)
    ventana = np.hanning(alto)[:, None] * np.hanning(ancho)[None, :]
    oscilacion = gris - gaussian_filter(gris, 3.)
    espectro = fft.fftshift(fft.fft2(oscilacion * ventana.astype(np.float32)))
    potencia = np.abs(espectro)
    fondo = gaussian_filter(np.log1p(potencia), 6.)
    relieve = np.log1p(potencia) - fondo
    amplio = (radio >= .115) & (radio <= .47)
    aislados = potencia == maximum_filter(potencia, 11)
    puntos = np.argwhere(amplio & aislados & (relieve >= 2.08))
    if not len(puntos):
        return foto, 0.
    magnitud = potencia[puntos[:, 0], puntos[:, 1]]
    orden = np.argsort(magnitud)[::-1][:20]
    picos = puntos[orden]
    filtro = np.ones(gris.shape, np.float32)
    for y, x in picos:
        # Retain diffuse high-frequency energy from dot edges around each peak.
        for cy, cx in ((y, x), ((2*(alto//2)-y) % alto, (2*(ancho//2)-x) % ancho)):
            a, b = max(cy-13, 0), min(cy+14, alto)
            c, d = max(cx-13, 0), min(cx+14, ancho)
            dif = (np.arange(a, b)[:, None] - cy)**2 + (np.arange(c, d) - cx)**2
            filtro[a:b, c:d] *= 1. - .986 * np.exp(-dif / 20.)
    tr = fft.fftshift(fft.fft2(oscilacion))
    borrado = fft.ifft2(fft.ifftshift(tr * (1. - filtro))).real
    fuerza = float(np.sqrt(np.mean(borrado**2)))
    if fuerza < .6:
        return foto, 0.
    return Image.fromarray(np.clip(gris - borrado, 0, 255).astype(np.uint8)), fuerza

def realzar_relieve(foto):
    g = np.asarray(foto.convert("L"), dtype=np.float32)
    grueso = gaussian_filter(g, 9.)
    amplitud = np.sqrt(gaussian_filter((g-grueso)**2, 13.) + 6.)
    ganancia = np.clip(10. / amplitud, 1., 2.2)
    tono = .62*g + .38*172.
    detalle = np.clip((g-grueso)*(ganancia-.62), -52, 52)
    return Image.fromarray(np.clip(tono + detalle, 0, 255).astype(np.uint8))

def limpiar_trama_local(foto):
    """Extrae picos locales que cambian de frecuencia a lo largo de la imagen."""
    g = np.asarray(foto.convert("L"), dtype=np.float32)
    H, W = g.shape
    tam = 160
    sobre = tam//2
    d = np.pad(g, tam//2, mode="reflect")
    acumulada = np.zeros_like(d)
    peso = np.zeros_like(d)
    f = (fft.fftfreq(tam)*tam).astype(int)
    rr = np.hypot(f[:, None], f[None, :])
    anillo = (rr > 14) & (rr < 74)
    mancha = np.hanning(tam).astype(np.float32)
    ventana = mancha[:, None]*mancha[None, :]
    for y in range(0, H+1, sobre):
        for x in range(0, W+1, sobre):
            rec = d[y:y+tam, x:x+tam]
            banda = rec - gaussian_filter(rec,3.)
            espectro = fft.fft2(banda * ventana)
            z = np.log1p(np.abs(espectro))
            base = gaussian_filter(z,3.1,mode="wrap")
            prominencia = z-base
            fuerte = z == maximum_filter(z, 7,mode="wrap")
            picos = np.argwhere(anillo & fuerte & (prominencia > 1.29) & (z > 5.65))
            if len(picos):
                amplitud = z[picos[:,0],picos[:,1]]
                filtro = np.ones_like(rec)
                for py,px in picos[np.argsort(amplitud)[-14:]]:
                    dy = np.minimum(np.abs(np.arange(tam)-py),tam-np.abs(np.arange(tam)-py))
                    dx = np.minimum(np.abs(np.arange(tam)-px),tam-np.abs(np.arange(tam)-px))
                    gauss = np.exp(-(dy[:,None]**2+dx[None,:]**2)/6.2)
                    filtro *= 1. - .96*gauss
                excluido = fft.ifft2(espectro*(1.-filtro)).real
                acumulada[y:y+tam,x:x+tam] += excluido * ventana
            peso[y:y+tam,x:x+tam] += ventana**2
    ruido = (acumulada/np.maximum(.01, peso))[sobre:sobre+H,sobre:sobre+W]
    fuerza = float(np.sqrt(np.mean(ruido**2)))
    if fuerza < .52:
        return foto,0.
    return Image.fromarray(np.clip(g - ruido,0,255).astype(np.uint8)), fuerza


def limitar_pagina(foto):
    """Localiza el interior de la hoja sobre un fondo de otra luminosidad."""
    import cv2
    g = np.asarray(foto.convert("L"))
    sm = cv2.resize(g,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    g2 = cv2.GaussianBlur(sm,(15,15),0)
    rec = np.quantile(g2,[.09,.78])
    if rec[1]-rec[0]<28.:
        return None
    umbral = float(.63*rec[0]+.37*rec[1])
    candidatos,_ = cv2.findContours((g2>umbral).astype(np.uint8),cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
    if not candidatos:
        return None
    a = max(candidatos,key=cv2.contourArea)
    lado = cv2.convexHull(a)
    area = cv2.contourArea(a)/g2.size
    fill = cv2.contourArea(lado)/g2.size
    if not .38<area<.91 or not .40<fill<.93 or area/fill<.91:
        return None
    mascara = np.zeros(g2.shape,np.uint8)
    cv2.fillConvexPoly(mascara,lado,1)
    mascara = cv2.erode(mascara,np.ones((13,13),np.uint8))
    return cv2.resize(mascara,(g.shape[1],g.shape[0]),interpolation=cv2.INTER_NEAREST)
