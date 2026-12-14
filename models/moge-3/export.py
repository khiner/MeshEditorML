# /// script
# requires-python = ">=3.14"
# dependencies = ["mlx==0.32.5", "numpy>=2"]
# ///
"""Regenerate `artifacts/image2normal.mlx`: the model at 16 bits, traced for five image shapes.

Input: a display-encoded image, (1, rows, columns, 3) from 0 to 1. Outputs:

* normal map and mask, (rows, columns, 4): x right, y up, z toward the viewer, each mapped to 0..1
* points and mask, (rows, columns, 4): x right, y down, z away from the viewer, before the camera's z shift
* the scale from a fitted point to metres

The check compares all three with PyTorch's on an example picture, from `reference.py`: normals within 1 degree, the
rest within 1%.
"""

import functools
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import reference_run, require, run_export
from standalone.exported import imported, tracing

import native

FUNCTION = HERE / "artifacts" / "image2normal.mlx"


def export() -> None:
    seen = reference_run(HERE)
    w = native.load({name.removeprefix("w/"): value for name, value in seen.items() if name.startswith("w/")})
    with tracing(FUNCTION, functools.partial(native.geometry, w), w) as trace:
        for rows, cols in native.GRIDS:
            trace(mx.zeros((1, rows * native.TEXELS, cols * native.TEXELS, 3)))


def check() -> None:
    function = imported(FUNCTION)
    for grid in ("42x42", "32x56"):
        image, normal, mask, points, metric = (
            reference_run(HERE)[f"{grid}/{name}"] for name in ("image", "normal", "mask", "points", "metric_scale")
        )
        ours, ours_points, scale = (np.array(a) for a in function(mx.array(image)[None]))
        ours_normal = (ours[..., :3] * 2 - 1) * (1, -1, -1)
        cosine = (ours_normal * normal).sum(-1) / np.linalg.norm(ours_normal, axis=-1)
        surface = mask > 0.5
        apart = np.linalg.norm(ours_points[..., :3] - points, axis=-1)[surface] / points[..., 2][surface]
        require({f"{grid} tokens, normals in degrees": np.degrees(np.arccos(cosine.clip(-1, 1))).mean()}, 1)
        errors = {"mask": np.abs(ours[..., 3] - mask).mean(), "points": apart.mean(), "scale": abs(scale / metric - 1)}
        require({f"{grid} tokens, {name}": error for name, error in errors.items()}, 0.01)


if __name__ == "__main__":
    run_export(__doc__, export, check)
