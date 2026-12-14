# /// script
# requires-python = ">=3.14"
# dependencies = ["mlx==0.32.5", "numpy>=2"]
# ///
"""Regenerate `artifacts/image2depth.mlx`.

(views, H, W, 3) sRGB images of one scene in [0, 1], optionally with (views, 9) cameras -> (views, H, W) depth,
(views, H, W) confidence and (views, 9) cameras, all float32. Traced for each size in `SIZES` and each view count
up to `VIEWS`, with and without cameras.

A camera is its position, its rotation as a quaternion with the real part last, and its vertical and horizontal
fields of view in radians, in the reference camera's frame: x right, y down, z away from the viewer. Depth is
correct up to one scale for the scene. Given cameras have the first at the origin and the other positions divided
by the median of their distances from it, as upstream scales them.

The check compares the function's output with the network's on a drawing, and its depth with upstream's from
`reference.py`, within 1e-2. It also compares upstream's depth with the network's at 32 bits on the CPU, within 1e-4.
"""

import sys
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import drawing, reference_run, require, run_export
from standalone.exported import departure, imported, relative_error, tracing

import native

WEIGHTS = HERE / "weights" / "model.safetensors"
FUNCTION = HERE / "artifacts" / "image2depth.mlx"
# (height, width): square, then 16:9 and 4:3 in both orientations
SIZES = ((504, 504), (280, 504), (504, 280), (378, 504), (504, 378))
VIEWS = 8


def network(dtype: mx.Dtype):
    w = native.load(WEIGHTS, dtype, SIZES)
    return w, lambda *inputs: native.geometry(w, *inputs)


def export() -> None:
    w, geometry = network(mx.float16)
    with tracing(FUNCTION, geometry, w) as trace:
        for height, width in SIZES:
            for views in range(1, VIEWS + 1):
                images = mx.zeros((views, height, width, 3))
                trace(images)
                trace(images, mx.zeros((views, 9)))


def check() -> None:
    read = imported(FUNCTION)

    # Three images are given cameras, since without them rounding could decide the reference image.
    _, geometry = network(mx.float16)
    picture = mx.array(drawing(*SIZES[1]))
    images = mx.stack([mx.roll(picture, 40 * i, axis=1) for i in range(3)])
    cameras = mx.array(
        [[0, 0, 0, 0, 0, 0, 1, 0.8, 1.2], [1, 0, 0, 0, 0.1, 0, 1, 0.8, 1.2], [0, 0, 1, 0.1, 0, 0, 1, 0.8, 1.2]]
    )
    errors = {}
    for inputs in ((images[:1],), (images[:2],), (images, cameras)):
        errors[f"{len(inputs[0])} images, depth, confidence and cameras at most"] = departure(read, geometry, *inputs)

    theirs = reference_run(HERE)
    precise = {}
    for size in ("504x504", "280x504"):
        image, depth = mx.array(theirs[f"{size}/image"])[None], theirs[f"{size}/depth"]
        errors[f"{size} depth"] = relative_error(read(image)[0][0], depth)
        with mx.stream(mx.cpu):
            precise[f"{size} depth at 32 bits"] = relative_error(network(mx.float32)[1](image)[0][0], depth)
    require(errors, 1e-2)
    require(precise, 1e-4)


if __name__ == "__main__":
    run_export(__doc__, export, check)
