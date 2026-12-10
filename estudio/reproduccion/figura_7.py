"""Dibuja la comparación de referencia y OCR en dos capturas sintéticas."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parent
FONT_PATH = ROOT.parents[1] / "android/app/src/main/res/font/atkinson.ttf"
INK = "#17252c"
MUTED = "#4e626b"
RULE = "#cbd5d9"
ERROR = "#a72d30"


def font(size):
    return ImageFont.truetype(str(FONT_PATH), size)


def align(ref, pred):
    """Alineamiento global de Levenshtein con desempate reproducible."""
    m, n = len(ref), len(pred)
    cost = [[0] * (n + 1) for _ in range(m + 1)]
    cost[0] = list(range(n + 1))
    for i in range(1, m + 1):
        cost[i][0] = i
        for j in range(1, n + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]))
    pairs = []
    i, j = m, n
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]):
            pairs.append((ref[i - 1], pred[j - 1], i - 1))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((ref[i - 1], None, i - 1))
            i -= 1
        else:
            pairs.append((None, pred[j - 1], None))
            j -= 1
    return cost[m][n], pairs[::-1]


def draw_cells(draw, values, errors, x, y):
    for i, value in enumerate(values):
        offset = x + 34 * i
        col = ERROR if errors[i] else INK
        if errors[i]:
            draw.rounded_rectangle((offset - 5, y - 6, offset + 28, y + 43), 5, fill="#fae3e0")
        if value is None:
            draw.line((offset + 4, y + 19, offset + 20, y + 19), fill=col, width=3)
            continue
        mask = ord(value) - 0x2800
        for bit in range(6):
            cx, cy = offset + 6 + 12 * (bit // 3), y + 5 + 13 * (bit % 3)
            draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4),
                         fill=col if mask & (1 << bit) else "#d5dde0")


def render(dataset, output):
    cases = json.loads((ROOT / "datos/figura_7.json").read_text(encoding="utf-8"))
    canvas = Image.new("RGB", (1560, 1020), "white")
    draw = ImageDraw.Draw(canvas)
    with ZipFile(dataset) as bundle:
        for index, case in enumerate(cases):
            base = 36 + index * 454
            raw = bundle.read(case["archivo"])
            if sha256(raw).hexdigest() != case["sha256"]:
                raise ValueError(f"No coincide la huella de {case['documento']}")
            errors, pairs = align(case["referencia"], case["prediccion"])
            if errors != case["ediciones"]:
                raise ValueError(f"No coincide el resultado de {case['documento']}")
            first_error = next((i for i, (a, b, _) in enumerate(pairs) if a != b), 0)
            start = min(max(0, first_error - 6), len(pairs) - 19)
            shown = pairs[start:start + 19]
            boxes = [case["cajas"][k] for _, _, k in shown if k is not None]
            with Image.open(BytesIO(raw)) as page:
                x1 = max(0, int(min(c[0] for c in boxes)) - 22)
                y1 = max(0, int(min(c[1] for c in boxes)) - 16)
                x2 = min(page.width, int(max(c[2] for c in boxes)) + 23)
                y2 = min(page.height, int(max(c[3] for c in boxes)) + 17)
                crop = ImageOps.contain(page.crop((x1, y1, x2, y2)).convert("RGB"), (672, 300))
            draw.text((38, base), f"{'AB'[index]}. {case['condicion_visible']}", font=font(41), fill=INK)
            draw.text((40, base + 58), f"Recorte de entrada · {case['documento']}",
                      font=font(28), fill=MUTED)
            draw.rounded_rectangle((38, base + 104, 731, base + 410), 12, outline=RULE, width=2)
            canvas.paste(crop, (38 + (693 - crop.width) // 2, base + 104 + (306 - crop.height) // 2))
            marked = [a != b for a, b, _ in shown]
            x = 782
            draw.text((x, base + 73), "Referencia del tramo", font=font(31), fill=INK)
            draw_cells(draw, [a for a, _, _ in shown], marked, x + 5, base + 124)
            draw.text((x, base + 201), "Salida OCR alineada", font=font(31), fill=INK)
            draw_cells(draw, [b for _, b, _ in shown], marked, x + 5, base + 250)
            rate = f"{100 * errors / len(case['referencia']):.2f}".replace(".", ",")
            draw.text((x, base + 344),
                      f"Página completa · {errors}/{len(case['referencia'])} ediciones · CER {rate} %",
                      font=font(27), fill=INK)
            draw.line((38, base + 435, 1518, base + 435), fill=RULE, width=2)
    draw.rounded_rectangle((38, 962, 63, 987), 4, fill="#fae3e0", outline=ERROR)
    draw.text((79, 956), "Discrepancia de patrón o celda ausente en el alineamiento",
              font=font(30), fill=MUTED)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, dpi=(300, 300))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path, help="ZIP del dataset Zenodo 25067034")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    render(args.dataset, args.out)


if __name__ == "__main__":
    main()
