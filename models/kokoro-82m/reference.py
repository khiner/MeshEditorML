# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["kokoro==0.9.4", "torch==2.7.*", "numpy<2.4"]
# ///
"""Run hexgrad's PyTorch model on fixed phonemes and save its output for the check in `export.py`."""

import sys
from pathlib import Path

import numpy as np
import torch
from kokoro import KModel

WEIGHTS = Path(__file__).parent / "weights" / "kokoro-82m"
VOICE = "af_heart"
# "The birch canoe slid on the smooth planks, and nobody heard it."
PHONEMES = "ðə bˈɜɹʧ kənˈu slˈɪd ˌɔn ðə smˈuð plˈæŋks, ænd nˈObˌɑdi hˈɜɹd ɪt."


def main() -> None:
    model = KModel("hexgrad/Kokoro-82M", str(WEIGHTS / "config.json"), str(WEIGHTS / "kokoro-v1_0.pth")).eval()
    voice = torch.load(WEIGHTS / "voices" / f"{VOICE}.pt", weights_only=True)
    tokens = [model.vocab[p] for p in PHONEMES if p in model.vocab]
    torch.manual_seed(0)
    with torch.no_grad():
        output = model(PHONEMES, voice[len(tokens) - 1], speed=1, return_output=True)
    np.savez(
        sys.argv[1],
        phonemes=PHONEMES,
        voice=VOICE,
        durations=output.pred_dur.numpy(),
        audio=output.audio.numpy(),
    )
    print(f"{len(tokens)} tokens, {int(output.pred_dur.sum())} frames, {len(output.audio)} samples")


if __name__ == "__main__":
    main()
