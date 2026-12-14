"""Regenerate `artifacts/speech2text.ggml`: a link to the 5-bit weights, for whisper.cpp's library."""

import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from meshml import linked

WEIGHTS = HERE / "weights" / "ggml-large-v3-turbo-q5_0.bin"

if __name__ == "__main__":
    linked(HERE / "artifacts" / "speech2text.ggml", WEIGHTS.resolve(strict=True))
