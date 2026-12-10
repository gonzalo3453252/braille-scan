"""Solapa dos etapas independientes de una lectura sin cambiar su orden de salida."""
from concurrent.futures import ThreadPoolExecutor


enabled = False
worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="BrailleScan-vistas")


def overlap(first, second):
    if not enabled:
        return first(), second()
    pending = worker.submit(second)
    try:
        result = first()
    except BaseException:
        if not pending.cancel():
            try:
                pending.result()
            except Exception:
                pass
        raise
    return result, pending.result()
