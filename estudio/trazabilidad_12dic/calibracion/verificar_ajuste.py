"""Comprueba el análisis de sensibilidad con los recuentos por página, sin imágenes."""
import csv
from pathlib import Path

def filas(nombre):
    with Path(__file__).with_name(nombre).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def exigir(ok, descripcion):
    if not ok:
        raise ValueError(descripcion)

def resumen(rows):
    return tuple(sum(int(x[k]) for x in rows) for k in ("ediciones", "celdas"))

def main():
    final = filas("regla_archivada.csv")
    ids = {r["pagina"]: int(r["en_mosaicos"]) for r in final}
    exigir(len(ids) == len(final) == 35 and sum(ids.values()) == 7, "Revisar las páginas")
    cruces = filas("cruces.csv")
    exigir(len(cruces) == 5 and not any(int(x["en_prueba_50"]) for x in cruces), "Revisar las listas")
    grupos = {"todos": None, "coinciden": 1, "sin_coincidencia": 0}
    for grupo, flag in grupos.items():
        seleccion = [x for x in final if flag is None or ids[x["pagina"]] == flag]
        e, n = resumen(seleccion)
        print(grupo, len(seleccion), e, n, f"{100*e/n:.4f} %")
    datos = filas("sensibilidad_paginas.csv")
    resultados = filas("sensibilidad_reglas.csv")
    exigir(len(datos) == 60 * 35 and len(resultados) == 180, "Número de registros")
    exigir(all(int(x["en_entrenamiento_previo"]) == ids[x["pagina"]] for x in datos), "Grupos")
    for g, flag in grupos.items():
        reglas = [x for x in resultados if x["subgrupo"] == g]
        exigir(len({r["regla"] for r in reglas}) == 60, g)
        paginas = {k for k, v in ids.items() if flag is None or flag == v}
        for reg in reglas:
            rows = [x for x in datos if x["regla"] == reg["regla"] and x["pagina"] in paginas]
            exigir(len(rows) == len(paginas) and {x["pagina"] for x in rows} == paginas, g)
            e, n = resumen(rows)
            exigir((e, n) == resumen([reg]), "Ediciones o celdas")
            exigir(sum(int(x["sin_lectura"]) for x in rows) == int(reg["sin_lectura"]), "Sin lectura")
            exigir(abs(100*e/n - float(reg["cer_micro_pct"])) < 0.000001, "CER")
        mejor = min(reglas, key=lambda x: (float(x["cer_micro_pct"]), int(x["sin_lectura"])))
        print("Umbral preliminar", g, mejor["umbral"], mejor["ediciones"], mejor["celdas"])

if __name__ == "__main__":
    main()
