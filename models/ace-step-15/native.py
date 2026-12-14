"""ACE-Step's sampling loop in MLX around the project's own MLX music model and autoencoder, for instrumental music
from a description. `export.py` records the fixed lyric, timbre and context."""

import math
from unittest.mock import patch

import mlx.core as mx
from acestep.models.mlx.dcw_correction_mlx import apply_mlx_dcw
from acestep.models.mlx.dit_model import MLXDiTLayer

# Settings as the pipeline runs them
STEPS = 8
CORRECTION = {"mode": "double", "scaler": 0.05, "high_scaler": 0.02, "wavelet": "haar"}
PEAK = 10 ** (-1 / 20)
# Frames decoded per tile, and read on each side. A sample depends on no frame farther away than 9, so tiling is exact.
TILE, AROUND = 100, 9


def decoded(autoencoder, latents: mx.array) -> mx.array:
    """(1, frames, 64) -> (1, samples, 2). Each tile adds zero times the previous tile's audio, so MLX evaluates the
    tiles in sequence and not side by side, which keeps the memory of all of them."""
    frames = latents.shape[1]
    parts, last = [], None
    for start in range(0, frames, TILE):
        end = min(start + TILE, frames)
        first, final = max(0, start - AROUND), min(frames, end + AROUND)
        tile = latents[:, first:final]
        if last is not None:
            tile = tile + 0 * last[:, :1, :1]
        audio = autoencoder.decode(tile)
        rate = audio.shape[1] // (final - first)
        last = audio[:, (start - first) * rate : (end - first) * rate]
        parts.append(last)
    return mx.concatenate(parts, axis=1)


def music(encoder, projector, decoder, autoencoder, fixed: mx.array, contexts: dict[int, mx.array]):
    """`fixed` holds the states before the description's, and `contexts` the context for each count of frames. Both
    have the dtype of the encoder and the decoder."""
    rotary, layer_call = decoder.rotary_emb, MLXDiTLayer.__call__
    # The rotations are 32-bit, which would promote every later layer, and its weights, to 32 bits.
    rotary._cos, rotary._sin = rotary._cos.astype(fixed.dtype), rotary._sin.astype(fixed.dtype)
    rotary.materialize_static_buffers()
    audio_dtype = autoencoder.decoder.conv1.weight.dtype

    def run(ids: mx.array, mask: mx.array, noise: mx.array) -> list[mx.array]:
        states = mx.concatenate([fixed, projector(encoder(ids))], axis=1)
        unread = mx.concatenate([mx.zeros((1, fixed.shape[1])), mx.where(mask > 0, 0.0, -math.inf)], axis=1)
        unread = unread[:, None, None, :].astype(fixed.dtype)

        def masked(layer, *arguments, **named) -> mx.array:
            """The model's own call does not mask the description's padding."""
            return layer_call(layer, *arguments, **named | {"encoder_attention_mask": unread})

        latents = noise.astype(fixed.dtype)
        with patch.object(MLXDiTLayer, "__call__", masked):
            for step in range(STEPS):
                time = 1.0 - step / STEPS
                t = mx.full((1,), time, dtype=latents.dtype)
                velocity, _ = decoder(latents, t, t, states, contexts[noise.shape[1]], use_cache=False)
                clean = latents - velocity * time
                latents = clean if step == STEPS - 1 else latents - velocity * (1 / STEPS)
                latents = apply_mlx_dcw(latents, clean, t_curr=time, enabled=True, **CORRECTION)
        audio = decoded(autoencoder, latents.astype(audio_dtype))[0].astype(mx.float32)
        return [audio * (PEAK / mx.maximum(mx.abs(audio).max(), 1e-6))]

    return run
