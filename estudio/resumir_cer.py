"""Regenera la tabla de CER Android 1.9 a partir de los resultados por imagen."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "resultados", type=Path, nargs="?",
        default=Path(__file__).parent / "resultados/cer_android_1.9_por_imagen.csv",
    )
    args = parser.parse_args()
    cases = defaultdict(list)
    with args.resultados.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            cases[row["grupo"], row["perfil"]].append((
                int(row["referencia"]), int(row["ediciones"]), int(row["celdas_leidas"]),
            ))
    print("| Conjunto | Modo | Fotos | Ediciones | Celdas de referencia | CER micro | CER macro | Falsos positivos |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for (group, profile), rows in sorted(cases.items()):
        reference = sum(length for length, _, _ in rows)
        edits = sum(errors for _, errors, _ in rows)
        micro = edits / reference
        macro = mean(errors / length for length, errors, _ in rows if length)
        false_positives = sum(length == 0 and predicted > 0 for length, _, predicted in rows)
        print(f"| {group} | {profile} | {len(rows)} | {edits} | {reference} | "
              f"{micro:.2%} | {macro:.2%} | {false_positives} |")


if __name__ == "__main__":
    main()
