"""Verifica las Tablas S7 y S8 sin imágenes ni bibliotecas externas."""
import csv
import hashlib
from pathlib import Path
from math import isclose

BASE = Path(__file__).resolve().parent


def read(name):
    with (BASE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    if not __debug__:
        raise RuntimeError("Ejecute Python sin -O")
    for line in (BASE / "SHA256.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        raw = (BASE / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == digest, name
    fit = read("estabilidad/resultado/predicciones.csv")
    test = read("estabilidad/historico/comparacion_50.csv")
    for key in ("archivo", "grupo"):
        assert {r[key] for r in fit}.isdisjoint(r[key] for r in test)
    for rows, n, groups, events in [(fit, 48, 25, 12), (test, 50, 50, 33)]:
        assert len(rows) == len({r["archivo"] for r in rows}) == n
        assert len({r["grupo"] for r in rows}) == groups
        assert sum(int(r["evento"]) for r in rows) == events
        assert all(int(r["evento"]) == (float(r["CER_celdas"]) > .05) for r in rows)
    for rows, file, methods in [
        (fit, "resultado/resumen.csv", ["Anidada anterior", "Anidada nueva"]),
        (test, "historico/historico.csv", ["Confianza", "Combinada", "Estabilidad"]),
    ]:
        totals = {r["metodo"]: r for r in read("estabilidad/" + file)}
        for name in methods:
            pos = [float(r[name]) for r in rows if r["evento"] == "1"]
            neg = [float(r[name]) for r in rows if r["evento"] == "0"]
            assert all(0 <= p <= 1 for p in pos + neg)
            hits = sum((p > q) + .5 * (p == q) for p in pos for q in neg)
            auc = hits / (len(pos) * len(neg))
            brier = sum((int(r["evento"]) - float(r[name])) ** 2 for r in rows) / len(rows)
            for key, value in [("AUROC", auc), ("Brier", brier)]:
                assert isclose(value, float(totals[name][key]), abs_tol=1e-12, rel_tol=0)
            print(f"{name} (n={len(rows)}): AUROC {auc:.6f}, Brier {brier:.6f}")


if __name__ == "__main__":
    verify()
