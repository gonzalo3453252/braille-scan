"""Interfaz compartida con el lector con zoom y el detector nuevo."""
import json

import tensores_ocr as torch

from lector_claridad import inspect_scene, read_claridad
from lector_zoom import fixed_models, recognize


def load_zoom(directory):
    rule = json.loads((directory / 'regla_zoom.json').read_text(encoding='utf-8'))
    assert rule['activo']
    nets = {f'semilla_{seed}': torch.jit.load(str(directory / f'celda_semilla_{seed}.pt'), map_location='cpu').eval()
            for seed in rule['semillas']}
    return fixed_models(directory), nets, rule['regla']


def previous(engine, zoom, policy, image):
    model, verifier, optics, filters = engine
    old = read_claridad(model, optics, {}, {'conjunto': verifier}, image, filters)['conjunto']
    _, scene = inspect_scene(image)
    assert policy['pantalla'][0] == policy['luz_debil'][0] == 'base'
    prepared = {'original': old, 'escena': scene, 'candidatas': {'base': old['renglones']}}
    baseline = recognize(engine, zoom, image, prepared, policy)['zoom_celda']
    return {'anterior': baseline, 'escena': scene}
