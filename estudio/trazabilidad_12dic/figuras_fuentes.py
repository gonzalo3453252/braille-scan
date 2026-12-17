"""Figuras 1 y 5. Solo usa secuencias sintéticas y conteos del estudio."""
import csv
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'reproduccion/datos'
FONT=ROOT.parents[1]/'android/app/src/main/res/font/atkinson.ttf'
ink='#152c3a'
petrol='#096f71'
light='#dbe5e9'
muted='#46616c'
rust='#a24120'
def text(draw,x,y,value,size=39,colour=ink,anchor='lm',strong=False):
    f=ImageFont.truetype(str(FONT),size)
    draw.text((x,y),str(value),fill=colour,font=f,anchor=anchor,stroke_width=1 if strong else 0,stroke_fill=colour)

def grid(d,x,y,delta,r,mask):
    for k in range(6):
        xx=x+(k//3)*delta
        yy=y+(k%3)*delta
        active=mask&(1<<k)
        d.ellipse((xx-r,yy-r,xx+r,yy+r),fill=petrol if active else 'white',
                  outline=petrol if active else '#97adb5',width=max(3,r//7))

def fig1(out):
    sample=json.loads((DATA/'figura_7.json').read_text(encoding='utf-8-sig'))[0]
    assert sample['documento']=='S-TEST-0001' and sample['referencia']==sample['prediccion']
    s=sample['prediccion'][:12]
    assert s=='⠨⠇⠁⠛⠥⠁⠗⠙⠊⠁⠝⠁'
    im=Image.new('RGB',(2000,720),'white')
    d=ImageDraw.Draw(im)
    text(d,24,48,'A. Puntos de la celda',46,strong=True)
    grid(d,182,188,145,47,ord(s[3])-0x2800)
    for j in range(3):
        text(d,88,188+145*j,j+1,45,ink,'mm')
        text(d,421,188+145*j,j+4,45,ink,'mm')
    text(d,265,580,'g   ·   puntos 1, 2, 4 y 5',42,petrol,'mm',True)
    text(d,265,648,'Código Unicode U+281B',39,ink,'mm')
    d.line((585,20,585,690),fill=light,width=4)
    text(d,636,48,'B. Lectura de las primeras doce celdas',46,strong=True)
    for i,c in enumerate(s):
        x=690+i*111+(46 if i>=3 else 0)
        if i==3:
            d.rounded_rectangle((x-52,115,x+52,465),radius=12,fill='#e7f4f0',outline=petrol,width=3)
        grid(d,x-20,207,40,14,ord(c)-0x2800)
        text(d,x,396,('↑la'+'guardiana')[i] if i else 'May.',40 if i else 35,ink,'mm',i==3)
    d.line((639,514,1970,514),fill=light,width=4)
    text(d,640,577,'Texto reconstruido',38,muted)
    text(d,640,649,'La guardiana',52,petrol,strong=True)
    text(d,1960,649,'S-TEST-0001',36,muted,'rm')
    im.save(out/'lectura_sintetica.png',dpi=(320,320))

def fig5(out):
    with (DATA/'V9_por_pagina.csv').open(encoding='utf-8-sig',newline='') as fh:
        samples=[row for row in csv.DictReader(fh) if row['perfil']=='original' and row['fuente']=='angelina']
    assert len(samples)==8
    samples.sort(key=lambda v: -int(v['emparejadas_iou50'])/int(v['celdas_referencia']))
    assert samples[0]['archivo']=='P00356' and samples[-1]['archivo']=='P00577'
    im=Image.new('RGB',(2000,887),'white')
    d=ImageDraw.Draw(im)
    for x,title,anch in [(28,'Página','lm'),(382,'Celdas de referencia','lm'),(1552,'Pares / total','mm'),(1855,'CER (%)','mm')]:
        text(d,x,61,title,43,ink,anch,True)
    d.line((22,111,1970,111),fill=ink,width=4)
    for j,row in enumerate(samples):
        n=int(row['celdas_referencia'])
        k=int(row['emparejadas_iou50'])
        assert n-k==int(row['celdas_sin_emparejar'])
        y=161+j*79
        if j%2: d.rectangle((20,y-38,1975,y+38),fill='#f5f8f8')
        text(d,30,y,('A  ' if j==0 else 'B  ' if j==7 else '    ')+row['archivo'],41,ink,'lm',j in (0,7))
        d.rectangle((382,y-19,1350,y+19),fill='#dfb199')
        d.rectangle((382,y-19,382+round(k/n*968),y+19),fill=petrol)
        text(d,1552,y,f'{k} / {n}',43,ink,'mm')
        pct=100*int(row['distancia_celdas'])/int(row['longitud_referencia'])
        text(d,1855,y,f'{pct:.2f}'.replace('.',','),43,rust if pct>50 else ink,'mm',j in (0,7))
    d.line((20,762,1975,762),fill=light,width=3)
    for x,col,label in [(382,petrol,'Con pareja (IoU ≥ 0,50)'),(1100,'#dfb199','Sin pareja')]:
        d.rectangle((x,809,x+56,844),fill=col)
        text(d,x+79,826,label,41)
    im.save(out/'emparejamiento_ocho.png',dpi=(320,320))

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('salida',type=Path)
    dest=cli.parse_args().salida
    dest.mkdir(parents=True,exist_ok=True)
    fig1(dest)
    fig5(dest)
