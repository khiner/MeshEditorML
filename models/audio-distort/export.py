# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.7.*", "coremltools==9.0", "numpy<2.4", "safetensors"]
# ///
"""Regenerate `artifacts/`: the trained network as a compiled Core ML model for BNNS Graph.

`audio-distort.mlmodelc` maps `audio`, (1, 1, 638), a block of 128 samples after 510 of history, and `pedal`, (1, 3)
one-hot, to `processed`, (1, 1, 128). The check compares it with the PyTorch network on a block per pedal, within 1e-5.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from safetensors.torch import load_file

from native import HISTORY, PEDALS, SAMPLE_RATE, WEIGHTS, Distort, stored

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import require, run_export

ARTIFACTS = HERE / "artifacts"
FUNCTION = ARTIFACTS / "audio-distort.mlmodelc"
BLOCK = 128


def load() -> Distort:
    net = Distort().eval()
    net.load_state_dict(stored(load_file(WEIGHTS)))
    return net


def export() -> None:
    audio, pedal = torch.zeros(1, 1, HISTORY + BLOCK), torch.zeros(1, len(PEDALS))
    model = ct.convert(
        torch.jit.trace(load(), (audio, pedal)),
        convert_to="mlprogram",
        inputs=[ct.TensorType("audio", audio.shape, np.float32), ct.TensorType("pedal", pedal.shape, np.float32)],
        outputs=[ct.TensorType("processed", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS15,
    )
    ARTIFACTS.mkdir(exist_ok=True)
    shutil.rmtree(FUNCTION, ignore_errors=True)
    with tempfile.TemporaryDirectory() as scratch:
        package = f"{scratch}/{FUNCTION.stem}.mlpackage"
        model.save(package)
        subprocess.run(["xcrun", "coremlcompiler", "compile", package, ARTIFACTS], check=True)


def check() -> None:
    t = torch.arange(HISTORY + BLOCK) / SAMPLE_RATE
    audio = 0.5 * torch.exp(-3 * t) * (torch.sin(2 * torch.pi * 196 * t) + 0.5 * torch.sin(2 * torch.pi * 392 * t))
    net, model = load(), ct.models.CompiledMLModel(str(FUNCTION))
    for name, pedal in zip(PEDALS, torch.eye(len(PEDALS)), strict=True):
        given = {"audio": audio[None, None], "pedal": pedal[None]}
        with torch.no_grad():
            expected = net(*given.values()).numpy()
        processed = model.predict({key: value.numpy() for key, value in given.items()})["processed"]
        require({name: np.abs(processed - expected).max()}, 1e-5)


if __name__ == "__main__":
    run_export(__doc__, export, check)
