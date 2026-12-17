"""Superponer los cambios únicamente sobre una copia local limpia de Android 1.9.1."""
from pathlib import Path
import hashlib,zipfile,shutil,sys,json
wd=Path(__file__).resolve().parent
app=Path(sys.argv[1]).resolve()
assert 'pe.unmsm.braillescan.finalapp.usb' in (app/'app/build.gradle.kts').read_text('utf8')
asset=app/'app/src/main/assets/ocr_modelos_19.zip'
expected=json.loads((wd/'fijado.json').read_text('utf8'))['huellas']
extras=('dot_42.npz','dot_123.npz','dot_2026.npz','calib.json')
for n in extras:
 if hashlib.sha256((wd/n).read_bytes()).hexdigest()!=expected[n]:print('Pesos locales distintos de la huella original',n)
with zipfile.ZipFile(asset) as z:
 assert len(z.namelist())==45 and not set(extras).intersection(z.namelist()) and z.testzip() is None
shutil.copytree(wd/'cambios_android',app,dirs_exist_ok=True)
with zipfile.ZipFile(asset,'a',zipfile.ZIP_DEFLATED) as z:
 for n in extras:z.write(wd/n,n)
with zipfile.ZipFile(asset) as z:assert z.testzip() is None
print('Se integraron los archivos de 1.9.1 Lab.')
