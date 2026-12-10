"""Reconstruye tablas y figuras del artículo a partir de resultados archivados."""

from argparse import ArgumentParser
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figura_7 import render


BASE = Path(__file__).resolve().parent
DATA = BASE / "datos"
COLORS = ("#26607d", "#a14932", "#37746c", "#8c6439")
NAMES = {"angelina": "Angelina", "dsbi": "DSBI", "ibero": "Iberoamericano"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def finish(fig, output, number):
    fig.savefig(output / f"figura_{number:02}.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figure_contrasts(output):
    estimates = json.loads((output / "contrastes.json").read_text(encoding="utf-8"))["paired"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout="constrained")
    for ax, (source, result) in zip(axes, estimates.items(), strict=True):
        for i, entry in enumerate(result["cambios"].values()):
            ax.plot([100 * x for x in entry["ic95"]], [i, i], color=COLORS[i], linewidth=2)
            ax.scatter(100 * entry["estimacion"], i, color=COLORS[i], zorder=2)
        ax.set_title(NAMES[source])
        ax.axvline(0, color="#a6b4ba", linestyle="--")
        ax.set_yticks(range(3), labels=list(result["cambios"]))
        ax.set_xlabel("Cambio en CER micro (pp)")
    finish(fig, output, 2)


def figure_distribution(output):
    raw = rows(DATA / "V8_por_pagina.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout="constrained")
    for color, source in zip(COLORS, ("angelina", "dsbi")):
        data = sorted(100 * float(r["dist_celda"]) / float(r["n_celda"]) for r in raw
                      if r["modelo"] == "V3_E6_Aumentos_Controlados_seed42" and r["fuente"] == source
                      and float(r["n_celda"] or 0) > 0)
        axes[0].step(data, [100 * i / len(data) for i in range(1, len(data) + 1)],
                     where="post", color=color, label=f"{NAMES[source]} (n={len(data)})")
        axes[1].plot([5, 10, 50], [sum(v <= t for v in data) for t in (5, 10, 50)],
                     "o-", color=color, label=NAMES[source])
    axes[0].set(xlabel="CER por entrada (%)", ylabel="Entradas acumuladas (%)")
    axes[1].set(xlabel="Umbral de CER (%)", ylabel="Entradas hasta el umbral", xticks=[5, 10, 50])
    for ax in axes:
        ax.legend(frameon=False)
    finish(fig, output, 3)


def figure_dsbi(output):
    raw = [r for r in rows(DATA / "V8_por_pagina.csv")
           if r["modelo"] == "V3_E6_Aumentos_Controlados_seed42" and r["fuente"] == "dsbi"]
    matched = sum(int(float(r["tp"] or 0)) for r in raw)
    correct = sum(int(float(r["patrones_exactos"] or 0)) for r in raw)
    if (matched, correct) != (1413, 1260):
        raise ValueError(f"Los conteos de DSBI difieren del artículo: {matched}, {correct}")
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.7), layout="constrained")
    axes[0].bar_label(axes[0].bar(["Frente", "Reverso"], [3.10, 0], color=COLORS[:2]), fmt="%.2f %%")
    axes[0].set(ylabel="Celdas emparejadas (%)", ylim=(0, 3.8))
    axes[1].bar_label(axes[1].bar(["Patrón exacto", "Patrón distinto"], [correct, matched - correct],
                                  color=COLORS[:2]))
    axes[1].set(ylabel="Celdas emparejadas", ylim=(0, 1450))
    finish(fig, output, 5)


def figure_risk(output):
    risk = rows(DATA / "riesgo_cobertura.csv")
    reliability = rows(DATA / "calibracion_validacion.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for color, name in zip(COLORS, ("Confianza", "Geometría", "Calidad", "Combinada"), strict=True):
        series = [r for r in risk if r["umbral_CER_pct"] == "5" and r["regresion"] == name]
        axes[0].plot([float(r["cobertura"]) for r in series],
                     [float(r["CER_retenido"]) for r in series], color=color, label=name)
        if name in {"Confianza", "Combinada"}:
            bins = [r for r in reliability if r["umbral_CER_pct"] == "5" and
                    r["regresion"] == name and int(r["n"]) > 0]
            axes[1].scatter([float(r["prob_media"]) for r in bins],
                            [float(r["fraccion_observada"]) for r in bins],
                            s=[12 + 6 * int(r["n"]) for r in bins], color=color, label=name, alpha=.82)
    axes[0].set(xlabel="Cobertura", ylabel="CER retenido")
    axes[1].plot([0, 1], [0, 1], color="#a6b4ba", linestyle="--")
    axes[1].set(xlabel="Probabilidad media", ylabel="Frecuencia observada", xlim=(0, 1), ylim=(0, 1))
    for ax in axes:
        ax.legend(frameon=False)
    finish(fig, output, 6)


def figure_android(output):
    cases = rows(DATA / "tablas_maquetadas/tabla_10.csv")
    labels = ["Angelina\nGeneral", "Angelina\nDoble cara", "Sintéticas\nGeneral"]
    fig, ax = plt.subplots(figsize=(7.1, 4.3), layout="constrained")
    x = range(len(cases))
    for offset, field, label, color in (
        (-0.17, "Micro_pct", "CER micro", COLORS[0]),
        (0.17, "Macro_pct", "CER macro", COLORS[2]),
    ):
        bars = ax.bar([i + offset for i in x], [float(r[field]) for r in cases],
                      width=.33, color=color, label=label)
        ax.bar_label(bars, labels=[f"{float(r[field]):.2f}".replace(".", ",") for r in cases], padding=3)
    ax.axhline(5, color="#a14932", linewidth=1, linestyle="--", label="Meta exploratoria (5 %)")
    ax.set(ylabel="Error de celdas (%)", xticks=list(x), xticklabels=labels, ylim=(0, 10))
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.6)
    ax.spines[["top", "right"]].set_visible(False)
    finish(fig, output, 9)


def copy_local_panels(manuscript, output):
    """Recupera los compuestos fotográficos del manuscrito local autorizado."""
    with ZipFile(manuscript) as package:
        for n, asset in ((1, "image1.png"), (4, "image9.png"), (8, "image2.png")):
            (output / f"figura_{n:02}.png").write_bytes(package.read(f"word/media/{asset}"))


def write_markdown(output):
    def line(values):
        return "| " + " | ".join(" ".join(v.split()).replace("|", "\\|") for v in values) + " |\n"

    for source in sorted((DATA / "tablas_maquetadas").glob("tabla_*.csv")):
        table = rows(source)
        header = list(table[0])
        content = line(header) + line(["---"] * len(header))
        content += "".join(line(row[c] for c in header) for row in table)
        (output / f"{source.stem}.md").write_text(content, encoding="utf-8")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dataset", type=Path, help="ZIP de imágenes sintéticas de Zenodo")
    p.add_argument("--paneles-locales", type=Path, help="DOCX anfitrión para recuperar los paneles 1, 4 y 8")
    args = p.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(BASE / "reproducir_tablas.py")], check=True,
                   env={**os.environ, "BRAILLESCAN_SALIDA": str(output)})
    write_markdown(output)
    for draw in (figure_contrasts, figure_distribution, figure_dsbi, figure_risk, figure_android):
        draw(output)
    if args.dataset:
        render(args.dataset, output / "figura_07.png")
    if args.paneles_locales:
        copy_local_panels(args.paneles_locales, output)


if __name__ == "__main__":
    main()
