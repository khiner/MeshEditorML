"""A small causal network that maps clean guitar audio to the output of one of three overdrive pedals."""

from pathlib import Path

import torch
from torch import nn

PEDALS = ("BluesDriver", "TubeScreamer", "RAT")
CHANNELS = 16
DILATIONS = (1, 2, 4, 8, 16, 32, 64, 128)
HISTORY = 2 * sum(DILATIONS)  # Input samples before the first output sample
SAMPLE_RATE = 48000
WEIGHTS = Path(__file__).parent / "weights" / "model.safetensors"


class Distort(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Conv1d(1 if i == 0 else CHANNELS, CHANNELS, 3, dilation=d) for i, d in enumerate(DILATIONS)
        )
        self.scale = nn.ModuleList(nn.Linear(len(PEDALS), CHANNELS, bias=False) for _ in DILATIONS)
        self.shift = nn.ModuleList(nn.Linear(len(PEDALS), CHANNELS, bias=False) for _ in DILATIONS)
        self.mix = nn.Conv1d(CHANNELS, 1, 1)
        for scale, shift in zip(self.scale, self.shift, strict=True):
            nn.init.ones_(scale.weight)
            nn.init.zeros_(shift.weight)

    def forward(self, x: torch.Tensor, pedal: torch.Tensor) -> torch.Tensor:
        """Map (batch, 1, samples) and (batch, pedals) to (batch, 1, samples - HISTORY)."""
        for i, (layer, scale, shift) in enumerate(zip(self.layers, self.scale, self.shift, strict=True)):
            y = torch.tanh(layer(x) * scale(pedal)[:, :, None] + shift(pedal)[:, :, None])
            # A layer's output lines up with the end of its input, so the residual is the input's tail.
            x = y if i == 0 else y + x[:, :, -y.shape[2] :]
        return self.mix(x)


def stored(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Convert between PyTorch's layout and the weights file's, with convolutions as (out, kernel, in)."""
    return {name: (w.transpose(1, 2) if w.ndim == 3 else w).contiguous() for name, w in state.items()}
