"""Convierte los pesos TorchScript del lector en modelos ONNX de entrada dinámica."""
from argparse import ArgumentParser
from pathlib import Path
import shutil

import numpy as np
import onnxruntime as ort
import torch
from torch import nn


class FixedAdaptivePool(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_h, self.output_w = output_size

    def forward(self, features):
        # La red de recortes recibe celdas de 48 × 36 y entrega un mapa de 6 × 5.
        rows = []
        for row in range(self.output_h):
            top = row * 6 // self.output_h
            bottom = ((row + 1) * 6 + self.output_h - 1) // self.output_h
            cols = []
            for col in range(self.output_w):
                left = col * 5 // self.output_w
                right = ((col + 1) * 5 + self.output_w - 1) // self.output_w
                cols.append(features[:, :, top:bottom, left:right].mean((2, 3), keepdim=True))
            rows.append(torch.cat(cols, 3))
        return torch.cat(rows, 2)


def choose(model, filename):
    if model.original_name in ("CellReader", "Verifier"):
        if model.original_name == "CellReader":
            from red_zoom import CellReader
            eager, channels = CellReader().eval(), 2
        else:
            from red_evidencia import Verifier
            eager, channels = Verifier().eval(), 4
        eager.load_state_dict(model.state_dict())
        for layer in eager.modules():
            if isinstance(layer, nn.Sequential) and isinstance(layer[-1], nn.AdaptiveAvgPool2d):
                layer[-1] = FixedAdaptivePool(layer[-1].output_size)
        return eager, torch.randint(0, 256, (3, channels, 48, 36), dtype=torch.uint8), False
    channels = next(model.parameters()).shape[1]
    return model, torch.rand(1, channels, 128, 136), True


def convert(source, target):
    original = torch.jit.load(str(source), map_location="cpu").eval()
    eager, sample, spatial = choose(original, source)
    axes = {0: "lote"}
    if spatial:
        axes.update({2: "alto", 3: "ancho"})
    target.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        expected = original(sample).numpy()
        torch.onnx.export(eager, (sample,), str(target), input_names=["entrada"], output_names=["salida"],
                          dynamic_axes={"entrada": axes}, opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    tested = session.run(None, {"entrada": sample.numpy()})[0]
    np.testing.assert_allclose(tested, expected, atol=0.0006, rtol=0.0015)
    if spatial:
        sample = torch.rand(2, sample.shape[1], 119, 153)
        with torch.no_grad():
            expected = original(sample).numpy()
        tested = session.run(None, {"entrada": sample.numpy()})[0]
        np.testing.assert_allclose(tested, expected, atol=0.0006, rtol=0.0015)
    print(f"{source.name} -> {target.name} ({tested.shape})", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("origen", type=Path)
    parser.add_argument("destino", type=Path)
    parser.add_argument("--modelo", help="Exporta solo un modelo para depurar")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    source, out = args.origen.resolve(), args.destino.resolve()
    import sys
    sys.path.insert(0, str(source))
    for file in sorted(source.rglob("*")):
        if file.suffix not in (".pt", ".json", ".onnx"):
            continue
        rel = file.relative_to(source)
        if file.suffix == ".pt":
            if not args.modelo or args.modelo == rel.as_posix():
                convert(file, out / rel.with_suffix(".onnx"))
        elif not args.modelo:
            target = out / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)


if __name__ == "__main__":
    main()
