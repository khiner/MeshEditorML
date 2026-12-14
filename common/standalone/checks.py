"""What the exports' checks share with the programs that run the original models, without MLX."""

import argparse
import functools
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np


def drawing(height: int, width: int) -> np.ndarray:
    """Smooth gradients, a red disk and a blue rectangle, (H, W, 3) float32 in [0, 1]."""
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    y, x = y / height, x / width
    image = np.stack([x, y, 0.5 + 0.5 * np.sin(12 * x) * np.cos(9 * y)], axis=-1)
    image[(x - 0.35) ** 2 + (y - 0.4) ** 2 < 0.04] = (0.9, 0.2, 0.1)
    image[(np.abs(x - 0.7) < 0.12) & (np.abs(y - 0.65) < 0.2)] = (0.1, 0.3, 0.8)
    return image


@functools.cache
def reference_run(model: Path) -> dict[str, np.ndarray]:
    """What the model's `reference.py` saves."""
    with tempfile.TemporaryDirectory() as scratch:
        file = f"{scratch}/theirs.npz"
        subprocess.run(["uv", "run", "--quiet", "reference.py", file], check=True, cwd=model)
        return dict(np.load(file))


def require(errors: dict[str, float], limit: float) -> None:
    """Exit if an error is not a number or over the limit."""
    for name, error in errors.items():
        print(f"{name}: error {error:.2g}")
    if not all(error <= limit for error in errors.values()):
        sys.exit(f"an error is not within {limit:g}")


def run_export(doc: str, export: Callable[[], None], check: Callable[[], None]) -> None:
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    if not parser.parse_args().check:
        export()
    check()
