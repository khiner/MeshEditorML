# /// script
# requires-python = ">=3.14"
# dependencies = ["demucs-mlx==1.6.1", "mlx==0.32.5"]
# ///
"""Regenerate `artifacts/`: the exported function.

`audio-separate.mlx` maps a segment, (1, 2, 343980) float32 at 44.1 kHz, to its stems, (1, 4, 2, 343980): drums,
bass, other, vocals. The check compares it with `demucs-mlx`'s network, within 1e-3.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import require, run_export
from standalone.exported import departure, imported, tracing

FUNCTION = HERE / "artifacts" / "audio-separate.mlx"
SEGMENT = 343980  # Samples: 7.8 seconds


def load():
    os.environ["DEMUCS_MLX_CACHE_DIR"] = str(HERE / "weights")
    os.environ["DEMUCS_MLX_NO_DOWNLOAD"] = "1"
    import demucs_mlx.metal_kernels as kernels
    from demucs_mlx.model_converter import get_mlx_model

    # Plain MLX computes the same values as the package's Metal kernels, and can be exported.
    kernels.HAS_METAL = False
    return get_mlx_model("htdemucs").models[0]


def export() -> None:
    net = load()

    def separate(segment: mx.array) -> mx.array:
        # An attention layer keeps the projection it joins from its weights at its first call.
        for module in net.modules():
            if hasattr(module, "_fused"):
                module._fused = False
        return net(segment)

    # `mx.contiguous`, a copy the package makes for its kernels, cannot be exported and changes no value.
    with patch.object(mx, "contiguous", lambda array, *_, **__: array), tracing(FUNCTION, separate, net) as trace:
        trace(mx.zeros((1, 2, SEGMENT)))


def check() -> None:
    segment = 0.1 * mx.random.normal((1, 2, SEGMENT), key=mx.random.key(0))
    require({"stems": departure(imported(FUNCTION), load(), segment)}, 1e-3)


if __name__ == "__main__":
    run_export(__doc__, export, check)
