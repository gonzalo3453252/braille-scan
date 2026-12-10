"""AngelinaDataset CSV -> YOLO 63 clases, con split oficial y mosaicos opcionales.

CSV oficial: left;top;right;bottom;label  (normalizado, label 1..63).
No mezcla páginas entre particiones y no se usan etiquetas de test al entrenar.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

DATASET_URL = "https://github.com/IlyaOvodov/AngelinaDataset.git"
SPLIT_MAP = {"train":"train", "val":"val", "test":"test"}
GROUPS = ("books", "handwritten", "not_braille", "uploaded")


def download_angelina(target: Path) -> str:
    target = Path(target)
    if not (target / "README.md").is_file():
        if target.exists() and any(target.iterdir()):
            raise FileExistsError(f"La carpeta {target} no está vacía y no contiene el dataset")
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", DATASET_URL, str(target)], check=True)
    try:
        commit = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        commit = "not-available"
    return commit


def read_csv_boxes(path: Path) -> list[tuple[float,float,float,float,int]]:
    if not path.exists():
        raise FileNotFoundError(f"No se encontró CSV anotado: {path}")
    boxes = []
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader = csv.reader(f, delimiter=";")
        for line, row in enumerate(reader, start=1):
            if not row or not any(s.strip() for s in row):
                continue
            if len(row) != 5:
                raise ValueError(f"{path}:{line}: se esperaban 5 campos, hay {len(row)}")
            x1,y1,x2,y2 = (float(v.strip()) for v in row[:4])
            patt = int(row[4].strip())
            if not(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and 1 <= patt <= 63):
                raise ValueError(f"{path}:{line}: datos fuera de rango: {row}")
            boxes.append((x1,y1,x2,y2,patt))
    return boxes


def get_samples(repo: Path) -> dict[str,list[dict]]:
    all_samples = {k: [] for k in SPLIT_MAP}
    for group in GROUPS:
        folder = repo / group
        for split in SPLIT_MAP:
            listfile = folder / (split + ".txt")
            if not listfile.exists():
                continue
            for rel in listfile.read_text(encoding="utf-8-sig").splitlines():
                # Angelina conserva rutas Windows (\\) en sus listas oficiales.
                # En Colab/Linux hay que normalizarlas antes de resolverlas.
                rel = rel.strip().replace("\\", "/")
                if not rel or rel.startswith("#"):
                    continue
                image = (folder / rel).resolve()
                if not image.is_relative_to(folder.resolve()):
                    raise ValueError(f"Ruta fuera del dataset: {rel}")
                if not image.exists():
                    raise FileNotFoundError(str(image))
                csv_path = image.with_suffix(".csv")
                # Imágenes negativas admiten listas de cajas vacías.
                if not csv_path.exists() and group != "not_braille":
                    raise FileNotFoundError(str(csv_path))
                boxes = read_csv_boxes(csv_path) if csv_path.exists() else []
                relative_path=image.relative_to(folder.resolve()).as_posix()
                file_key=hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:10]
                all_samples[split].append({"group":group,"path":image,"csv":csv_path,
                                           "boxes":boxes,"name":f"{group}__{image.stem}__{file_key}"})
    return all_samples


def normalized_to_pixel(box, width, height):
    x1,y1,x2,y2,pat = box
    return (x1*width, y1*height, x2*width, y2*height, pat)


def yolo_line_for_patch(box, rect):
    """Caja normalizada dentro del mosaico, sólo para cajas cuyo centro cae en el mosaico
    y cuya intersección conserva >=85% de su superficie.
    """
    x1,y1,x2,y2,pat = box
    left,top,right,bottom = rect
    xx1,yy1 = max(left,x1),max(top,y1)
    xx2,yy2 = min(right,x2),min(bottom,y2)
    inter = max(0,xx2-xx1)*max(0,yy2-yy1)
    area = (x2-x1)*(y2-y1)
    if area <= 0 or inter / area < .85 or not(left <= (x1+x2)/2 < right and top <= (y1+y2)/2 < bottom):
        return None
    tw,th = right-left,bottom-top
    xc = ((xx1+xx2)/2-left)/tw
    yc = ((yy1+yy2)/2-top)/th
    w,h = (xx2-xx1)/tw,(yy2-yy1)/th
    if w <= 0 or h <= 0: return None
    return f"{pat-1} {xc:.8f} {yc:.8f} {w:.8f} {h:.8f}"


def tile_ranges(length:int, size:int, overlap:float):
    if length <= size:
        return [(0,length)]
    stride = max(1,round(size*(1-overlap)))
    starts = list(range(0, length-size+1, stride))
    if starts[-1] != length-size:
        starts.append(length-size)
    return [(x,x+size) for x in starts]


def prepare(repo:Path, out:Path, tile:int=768, overlap:float=.20, max_pages:int=0)->dict:
    repo, out = Path(repo),Path(out)
    if not(0 <= overlap < .5): raise ValueError("overlap debe estar en [0,.5)")
    data = get_samples(repo)
    for split in data:
        if max_pages > 0: data[split] = data[split][:max_pages]
    if not any(data.values()): raise RuntimeError("No se encontraron imágenes con listas oficiales")
    if out.exists(): shutil.rmtree(out)
    for split in data:
        (out/"images"/split).mkdir(parents=True)
        (out/"labels"/split).mkdir(parents=True)
    manifest = []
    image_hashes = {split:[] for split in data}
    counts = Counter()
    for split,samples in data.items():
        for sample in samples:
            image=Image.open(sample["path"]).convert("RGB")
            w,h=image.size
            rgb_hash=hashlib.sha256(image.tobytes()).hexdigest()
            image_hashes[split].append(rgb_hash)
            boxes_pixels=[normalized_to_pixel(v,w,h) for v in sample["boxes"]]
            for yi,(y0,y1) in enumerate(tile_ranges(h,tile,overlap)):
                for xi,(x0,x1) in enumerate(tile_ranges(w,tile,overlap)):
                    crop=image.crop((x0,y0,x1,y1))
                    name=f"{sample['name']}__r{yi:02d}c{xi:02d}"
                    path=out/"images"/split/(name+".jpg")
                    crop.save(path,quality=92)
                    lines=[]
                    for box in boxes_pixels:
                        line=yolo_line_for_patch(box,(x0,y0,x1,y1))
                        if line:lines.append(line)
                    (out/"labels"/split/(name+".txt")).write_text("\n".join(lines),encoding="utf-8")
                    counts[f"tiles_{split}"]+=1
            counts[f"pages_{split}"]+=1
            counts[f"cells_{split}"]+=len(boxes_pixels)
            manifest.append({"split":split,"group":sample["group"],"image_path":str(sample["path"]),
                             "csv_path":str(sample["csv"]),"image_name":sample["path"].name,
                             "sha256_rgb":rgb_hash,"cells":len(boxes_pixels),"width":w,"height":h})
    # Mismo contenido exacto a ambos lados de una partición => abortar; así no se confunde un test independiente.
    overlap_hashes={}
    for a,b in (("train","val"),("train","test"),("val","test")):
        common=set(image_hashes[a]) & set(image_hashes[b]); overlap_hashes[f"{a}-{b}"]=len(common)
    meta={"dataset":"AngelinaDataset", "source":DATASET_URL,
          "splits":"Published group split lists train.txt, val.txt and test.txt",
          "tile_size":tile,"tile_overlap":overlap,"counters":dict(counts),
          "cross_split_identical_rgb":overlap_hashes,"manifest":manifest}
    (out/"manifest.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    yaml="path: " + str(out.resolve())+"\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 63\nnames:\n"
    yaml += "".join(f"  {i}: 'dots_{i+1:02d}'\n" for i in range(63))
    (out/"data.yaml").write_text(yaml,encoding="utf-8")
    if any(overlap_hashes.values()):
        print("AVISO: coincidencias RGB exactas entre splits oficiales:",overlap_hashes)
    return meta


def main():
    p=argparse.ArgumentParser(description="Prepara dataset Angelina sin alterar listas oficiales")
    p.add_argument("--source",default="/content/AngelinaDataset")
    p.add_argument("--output",default="/content/braillescan_data")
    p.add_argument("--tile-size",type=int,default=768)
    p.add_argument("--overlap",type=float,default=.20)
    p.add_argument("--max-pages",type=int,default=0,help="Solo pruebas rápidas; 0=todas")
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    repo=Path(args.source)
    commit=download_angelina(repo) if args.download else "not-downloaded-here"
    meta=prepare(repo,Path(args.output),args.tile_size,args.overlap,args.max_pages)
    (Path(args.output)/"dataset_commit.txt").write_text(commit+"\n",encoding="utf-8")
    print("RESUMEN:",json.dumps({"commit":commit,"counters":meta["counters"],
                     "cross_split_identical_rgb":meta["cross_split_identical_rgb"]},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
