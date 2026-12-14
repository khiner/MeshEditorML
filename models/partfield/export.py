# /// script
# requires-python = ">=3.14"
# dependencies = ["mlx==0.32.5", "numpy>=2"]
# ///
"""Regenerate `artifacts/mesh2parts.mlx`, which holds two traces, selected by their argument:

* surface points (100000, 3) -> a feature per point (100000, 256)
* the features averaged over the texels of three planes (384, 128, 256) -> feature planes (3, 128, 128, 448)

The check compares the planes with PyTorch's from `reference.py`, within 3%.
"""

import sys
from pathlib import Path

import mlx.core as mx

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import reference_run, require, run_export
from standalone.exported import imported, relative_error, tracing

import native

FUNCTION = HERE / "artifacts" / "mesh2parts.mlx"


def export() -> None:
    w = native.load({name: value for name, value in reference_run(HERE).items() if name not in ("points", "part")})

    def features_or_planes(given: mx.array) -> mx.array:
        return native.point_features(w, given) if given.ndim == 2 else native.planes(w, given)

    with tracing(FUNCTION, features_or_planes, w) as trace:
        trace(mx.zeros((native.POINTS, 3)))
        trace(mx.zeros((3 * native.SIDE, native.SIDE, native.WIDTH)))


def check() -> None:
    function, seen = imported(FUNCTION), reference_run(HERE)
    points = mx.array(seen["points"])
    planes = function(native.laid(points, function(points)[0]))[0]
    require({"planes": relative_error(planes, seen["part"].transpose(0, 2, 3, 1))}, 0.03)


if __name__ == "__main__":
    run_export(__doc__, export, check)
