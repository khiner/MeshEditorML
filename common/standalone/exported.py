"""Helpers for the models' exports of MLX functions."""

import json
import shutil
import struct
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

# The page size of Apple silicon
PAGE = 16384
SAFETENSORS = {mx.float32: "F32", mx.float16: "F16", mx.bfloat16: "BF16", mx.uint32: "U32"}


def constant(values, dtype: mx.Dtype | None = None) -> mx.array:
    """A contiguous copy: a view that skips entries exports wrongly."""
    array = mx.contiguous(mx.array(values, dtype))
    mx.eval(array)
    return array


def write_weights(file: Path, weights: dict[str, mx.array]) -> None:
    """A safetensors file that the app maps and reads in place: the data starts on a page, and the tensors are in
    order of falling item size, so each starts on a multiple of its own."""
    header, end = {}, 0
    ordered = sorted(weights.items(), key=lambda item: (-item[1].itemsize, item[0]))
    for name, array in ordered:
        start, end = end, end + array.nbytes
        header[name] = {"dtype": SAFETENSORS[array.dtype], "shape": list(array.shape), "data_offsets": [start, end]}
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % PAGE)
    with file.open("wb") as out:
        out.write(struct.pack("<Q", len(text)) + text)
        for _, array in ordered:
            # numpy has no bfloat16, so write its bits.
            array = mx.contiguous(array)
            out.write(np.asarray(array.view(mx.uint16) if array.dtype == mx.bfloat16 else array).tobytes())


def signature(inputs, any_shape: bool = False) -> str:
    """The name of a trace's file, which the app builds from its inputs' shapes, or from their ranks for a trace
    of any shape."""
    return "_".join("x".join("n" if any_shape else str(side) for side in array.shape) or "-" for array in inputs)


@contextmanager
def tracing(folder: Path, function: Callable, *parts, any_shape: bool = False) -> Iterator[Callable]:
    """Write `folder/weights.safetensors`, and `folder/SHAPES.mlxfn` for each call of the yielded `trace(*inputs)`.

    `parts` are the modules and dicts that hold the function's weights. A trace reads the ones any trace uses as
    keyword inputs, so the traces share one copy. An array held anywhere else is saved inside every trace that
    uses it. Do not give a part whose code keeps arrays it derives from its weights: they would be one trace's
    inputs.

    With `any_shape`, a trace serves inputs of its ranks and types at any sizes, and its file is named by the ranks.
    Compilation is off meanwhile: a function cannot be saved with compiled pieces such as MLX's SiLU activation.
    """

    def held(part) -> dict[str, mx.array]:
        return dict(tree_flatten(part.parameters())) if isinstance(part, nn.Module) else dict(part)

    def hold(part, arrays: dict[str, mx.array]) -> None:
        part.update(tree_unflatten(list(arrays.items())) if isinstance(part, nn.Module) else arrays)

    originals = [held(part) for part in parts]
    weights = {f"{i}.{name}": array for i, original in enumerate(originals) for name, array in original.items()}

    def traced(*inputs, **given):
        for i, (part, original) in enumerate(zip(parts, originals, strict=True)):
            hold(part, {name: given.get(f"{i}.{name}", array) for name, array in original.items()})
        try:
            return function(*inputs)
        finally:
            for part, original in zip(parts, originals, strict=True):
                hold(part, original)

    traces, used, named = [], set(), {}

    def note(event: dict) -> None:
        """Record the weights a trace reads."""
        if event["type"] == "keyword_inputs":
            named.clear()
            named.update({name: key for key, name in event["keywords"]})
        elif event["type"] == "primitive":
            used.update(named[name] for name, *_ in event["inputs"] if name in named)

    yield lambda *inputs: traces.append(inputs)
    if folder.is_dir():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    mx.disable_compile()
    try:
        # A list and a dict, since the binding takes at most 1,024 keyword arguments.
        for inputs in traces:
            mx.export_function(note, traced, list(inputs), weights, shapeless=any_shape)
        weights = {name: array for name, array in weights.items() if name in used}
        write_weights(folder / "weights.safetensors", weights)
        for inputs in traces:
            file = folder / f"{signature(inputs, any_shape)}.mlxfn"
            mx.export_function(str(file), traced, list(inputs), weights, shapeless=any_shape)
    finally:
        mx.enable_compile()
    held_size = (folder / "weights.safetensors").stat().st_size / 2**20
    largest = max(file.stat().st_size for file in folder.glob("*.mlxfn")) / 2**20
    print(f"{folder.name}: weights {held_size:,.0f} MB, {len(traces)} traces of {largest:,.1f} MB or less")


def imported(folder: Path) -> Callable:
    """The function of a folder that `tracing` wrote, as the app calls it."""
    weights = mx.load(str(folder / "weights.safetensors"))

    def call(*inputs):
        file = folder / f"{signature(inputs)}.mlxfn"
        if not file.exists():
            file = folder / f"{signature(inputs, any_shape=True)}.mlxfn"
        return mx.import_function(str(file))(list(inputs), weights)

    return call


def relative_error(ours: mx.array, theirs: mx.array | np.ndarray) -> float:
    ours, theirs = (mx.array(part).astype(mx.float32) for part in (ours, theirs))
    return float(mx.linalg.norm(ours - theirs) / mx.linalg.norm(theirs))


def departure(exported: Callable, function: Callable, *inputs) -> float:
    """The largest relative error of an exported function's outputs from the outputs of the function it was traced from,
    or NaN if one is."""
    theirs = function(*inputs)
    theirs = [theirs] if isinstance(theirs, mx.array) else theirs
    return float(np.max([relative_error(a, b) for a, b in zip(exported(*inputs), theirs, strict=True)]))
