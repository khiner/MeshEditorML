# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.7.*", "coremltools==9.0", "numpy<2.4", "scipy", "soundfile"]
# ///
"""Regenerate `artifacts/`: each timbre's network as a compiled Core ML model for BNNS Graph.

`audio-transfer.TIMBRE.mlmodelc`: `audio` (1, 1, block) -> `processed`, the same size, where a block is the network's
stride. Each `normal_N` is an input of standard normal draws, each `uniform_N` of draws from [0, 1), and each `state_N`
is the previous block's `new_state_N`. The networks compute in 32-bit: 16-bit floats overflow in some, and lose most of
the accuracy of another.

`audio-transfer.TIMBRE.state`: the model's states after silence, which a program starts from: 32-bit floats, state after
state in the order of their sorted names.

The check runs the compiled models and the original TorchScript files block by block through the recordings in `data/`
with the same draws, after both settle on silence from zeros. Three networks predict part of each latent frame from the
last one, which grows a rounding difference from block to block, so the check gives those the original's last frame
every block. It also requires each stored state to be the one its compiled model settles on.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import coremltools as ct
import numpy as np
import soundfile
import torch
from scipy.signal import resample_poly

from native import TIMBRES, Trace, align, block_of, load

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import require, run_export

ARTIFACTS = HERE / "artifacts"
SETTLE = 40  # Blocks of silence, after which the output depends on the starting state only by rounding
RECORDINGS = ("music/Kevin_MacLeod_-_Vibe_Ace.hq.ogg", "speech/5703-47212-0000.hq.ogg")


def function(timbre: str) -> Path:
    return ARTIFACTS / f"audio-transfer.{timbre}.mlmodelc"


def settled(timbre: str) -> Path:
    return ARTIFACTS / f"audio-transfer.{timbre}.state"


def run(model: ct.models.CompiledMLModel, trace: Trace, given: dict, states: dict, seed: int):
    """The output and the new states of a block with the draws of `seed`."""
    torch.manual_seed(seed)
    for name, value in trace.inputs.items():
        if name.startswith(("normal", "uniform")):
            given[name] = (torch.randn_like if name.startswith("normal") else torch.rand_like)(value).numpy()
    result = model.predict(given | states)
    return result["processed"], {name: result[f"new_{name}"] for name in states}


def silent(timbre: str, trace: Trace) -> np.ndarray:
    """What `settled` holds: the compiled model's states after the silence, from zeros."""
    model = ct.models.CompiledMLModel(str(function(timbre)), ct.ComputeUnit.CPU_ONLY)
    given = {name: value.numpy() for name, value in trace.inputs.items()}
    states = {name: np.zeros_like(value) for name, value in given.items() if name.startswith("state")}
    for index in range(SETTLE):
        _, states = run(model, trace, given, states, index)
    return np.concatenate([states[name].ravel() for name in sorted(states)])


def export() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    # coremltools 9.0's pass negates a subtracted constant in place, which also negates it wherever else it is used.
    passes = ct.PassPipeline()
    passes.remove_passes({"common::fuse_conv_bias"})
    for timbre in TIMBRES:
        scripted = load(timbre)
        align(scripted)
        trace = Trace(scripted, block_of(scripted))
        states = [f"new_{name}" for name in trace.inputs if name.startswith("state")]
        model = ct.convert(
            torch.jit.trace(trace.module, tuple(trace.inputs.values()), check_trace=False),
            convert_to="mlprogram",
            inputs=[ct.TensorType(name, value.shape, np.float32) for name, value in trace.inputs.items()],
            outputs=[ct.TensorType(name, dtype=np.float32) for name in ("processed", *states)],
            compute_precision=ct.precision.FLOAT32,
            minimum_deployment_target=ct.target.macOS15,
            pass_pipeline=passes,
        )
        shutil.rmtree(function(timbre), ignore_errors=True)
        with tempfile.TemporaryDirectory() as scratch:
            package = f"{scratch}/{function(timbre).stem}.mlpackage"
            model.save(package)
            subprocess.run(["xcrun", "coremlcompiler", "compile", package, ARTIFACTS], check=True)
        silent(timbre, trace).tofile(settled(timbre))


def recordings(rate: int) -> np.ndarray:
    """Every recording in turn, mixed to one channel."""
    parts = []
    for file in RECORDINGS:
        audio, given = soundfile.read(HERE / "data" / file, dtype="float32", always_2d=True)
        parts.append(resample_poly(audio.mean(axis=1), rate, given))
    return np.concatenate(parts)


def error(timbre: str) -> float:
    """The root mean square of the difference from the original, relative to the original's."""
    ours, theirs = load(timbre), load(timbre)
    block, earlier = block_of(ours), align(ours)
    trace = Trace(ours, block)
    model = ct.models.CompiledMLModel(str(function(timbre)), ct.ComputeUnit.CPU_ONLY)
    audio = torch.from_numpy(np.concatenate([np.zeros(SETTLE * block, np.float32), recordings(TIMBRES[timbre][1])]))
    late = torch.cat([audio, torch.zeros(earlier)])[earlier:]
    given = {name: value.numpy() for name, value in trace.inputs.items()}
    states = {name: np.zeros_like(value) for name, value in given.items() if name.startswith("state")}
    latents = [name for name, (_, buffer) in zip(states, trace.states, strict=True) if buffer == "last_z"]
    difference, energy = 0.0, 0.0
    for index in range(len(audio) // block):
        states |= {name: theirs.last_z[:1].numpy().copy() for name in latents}
        torch.manual_seed(index)
        expected = theirs(late[index * block :][:block][None, None]).numpy()
        given["audio"] = audio[index * block :][:block][None, None].numpy()
        processed, states = run(model, trace, given, states, index)
        if index >= SETTLE:
            difference += np.square(processed - expected, dtype=np.float64).sum()
            energy += np.square(expected, dtype=np.float64).sum()
    return (difference / energy) ** 0.5


def stored_error(timbre: str) -> float:
    """The root mean square of the stored state's difference from the settled one, relative to the settled one's."""
    scripted = load(timbre)
    align(scripted)
    states = silent(timbre, Trace(scripted, block_of(scripted)))
    stored = np.fromfile(settled(timbre), np.float32)
    if stored.shape != states.shape:
        return float("nan")
    return float(np.sqrt(np.square(stored - states).sum() / np.square(states).sum()))


def check() -> None:
    require({timbre: error(timbre) for timbre in TIMBRES}, 1e-4)
    require({f"{timbre} state": stored_error(timbre) for timbre in TIMBRES}, 1e-4)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    run_export(__doc__, export, check)
