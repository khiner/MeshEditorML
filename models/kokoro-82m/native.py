"""The speech model of `kokoro-mlx` as two fixed-shape functions. Inputs are padded to a traced size, and the layers
that padding would change (recurrent layers, convolutions, instance norms, the STFT) are replaced to use the real count.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import mlx.core as mx
from kokoro_mlx import istftnet, modules

# Tokens include the two boundary tokens. A frame is 600 samples, 40 frames a second.
TOKENS = (64, 128, 256)
FRAMES = (128, 256, 512)
SAMPLES_A_FRAME = 600
HARMONICS = 9


def overlapped(windows: mx.array, hop: int) -> mx.array:
    """Overlap-add: (frames, length) -> (length + (frames - 1) * hop,)."""
    frames, length = windows.shape
    pieces = length // hop
    parts = windows.reshape(frames, pieces, hop)
    total = sum(mx.pad(parts[:, k], [(k, pieces - 1 - k), (0, 0)]) for k in range(pieces))
    return total.reshape(-1)


@contextmanager
def padded(count: mx.array, size: int, start: mx.array | None = None, noise: mx.array | None = None) -> Iterator[None]:
    """Replace the port's layers with ones for inputs of `size` tokens or frames, of which the first `count` are real.

    `start` and `noise` replace the vocoder's random draws.
    """

    def real(length: int) -> mx.array:
        """Every length in the model is a multiple of `size`, or one more than a multiple."""
        return count * (length // size) + length % size

    def kept(x: mx.array) -> mx.array:
        # `zeros_like` and not 0.0, with which the compiled function's peak is 250 MB higher
        return mx.where(mx.arange(x.shape[-1]) < real(x.shape[-1]), x, mx.zeros_like(x))

    def masked(kind: type):
        call = kind.__call__
        return patch.object(kind, "__call__", lambda layer, x: call(layer, kept(x)))

    def both_ways(lstm, x: mx.array) -> mx.array:
        """MLX's LSTM for both directions as a batch of two, so a step is one pass in place of two. The backward
        direction reads the real part reversed, then the padding."""
        at = mx.arange(x.shape[1])
        turned = mx.where(at < count, count - 1 - at, at)
        inputs = (lstm.fwd, x), (lstm.bwd, mx.take(x, turned, axis=1))
        given = mx.concatenate([mx.addmm(way.bias, part, way.Wx.T) for way, part in inputs])
        recurrent = mx.stack([lstm.fwd.Wh.T, lstm.bwd.Wh.T])
        hidden, cell, steps = None, None, []
        for step in range(x.shape[1]):
            gates = given[:, step : step + 1]
            if hidden is not None:
                gates = gates + hidden @ recurrent
            i, f, g, o = mx.split(gates, 4, axis=-1)
            cell = mx.sigmoid(i) * mx.tanh(g) if cell is None else mx.sigmoid(f) * cell + mx.sigmoid(i) * mx.tanh(g)
            hidden = mx.sigmoid(o) * mx.tanh(cell)
            steps.append(hidden)
        out = mx.concatenate(steps, axis=1)
        return mx.concatenate([out[:1], mx.take(out[1:], turned, axis=1)], axis=-1)

    def normed(x: mx.array, eps: float = 1e-5) -> mx.array:
        length = real(x.shape[-1])
        mean = kept(x).sum(axis=-1, keepdims=True) / length
        var = kept((x - mean) ** 2).sum(axis=-1, keepdims=True) / length
        return (x - mean) / mx.sqrt(var + eps)

    def between(x: mx.array, length: int) -> mx.array:
        """Linear interpolation. Samples past the real end repeat the last real input."""
        last = real(x.shape[1]) - 1
        at = mx.clip((mx.arange(length) + 0.5) * (x.shape[1] / length) - 0.5, 0, last)
        low = mx.floor(at).astype(mx.int32)
        share = (at - low)[:, None]
        return mx.take(x, low, axis=1) * (1 - share) + mx.take(x, mx.minimum(low + 1, last), axis=1) * share

    def transform(stft, wave: mx.array) -> tuple[mx.array, mx.array]:
        """The STFT, reflected about the last real sample."""
        samples = wave.shape[1]
        last = real(samples) - 1
        at = mx.arange(samples // stft.hop_length + 1)[:, None] * stft.hop_length + mx.arange(stft.n_fft)
        at = last - mx.abs(last - mx.abs(at - stft.n_fft // 2))
        windows = wave[0][mx.clip(at, 0, samples - 1)] * stft._window
        out = mx.fft.rfft(windows).T[None]
        # The last bin's zero imaginary part can be -0, which would turn its phase from pi to -pi.
        return kept(mx.abs(out)), kept(mx.arctan2(out.imag + 0.0, out.real))

    def inverse(stft, magnitude: mx.array, phase: mx.array) -> mx.array:
        windows = mx.fft.irfft(magnitude * mx.exp(1j * phase), axis=1) * stft._window[:, None]
        weights = mx.broadcast_to(stft._window[:, None] ** 2, windows.shape)
        wave, weight = (overlapped(kept(part)[0].T, stft.hop_length) for part in (windows, weights))
        half = stft.n_fft // 2
        return (wave / mx.maximum(weight, 1e-8))[None, None, half:-half]

    with (
        masked(modules.WeightNormConv1d),
        masked(modules.WeightNormConvTranspose1d),
        patch.object(modules.BiLSTM, "__call__", both_ways),
        patch.multiple(istftnet, instance_norm1d=normed, _interpolate_1d=between),
        patch.multiple(istftnet.iSTFT, transform=transform, inverse=inverse),
        patch.multiple(mx.random, uniform=lambda shape: start, normal=lambda shape: noise),
    ):
        yield


def text(model, ids: mx.array, count: mx.array, style: mx.array) -> list[mx.array]:
    predictor = model.predictor
    with padded(count, ids.shape[1]):
        encoded = model.bert_encoder(model.bert(ids, (mx.arange(ids.shape[1]) < count)[None]))
        x = predictor.text_encoder(encoded.transpose(0, 2, 1), style[:, 128:], None, None)
        frames = mx.sigmoid(predictor.duration_proj(predictor.lstm(x))).sum(axis=-1)
        return [frames[0], x[0], model.text_encoder(ids, None, None)[0].T]


def speech(
    model, en: mx.array, asr: mx.array, count: mx.array, style: mx.array, start: mx.array, noise: mx.array
) -> list[mx.array]:
    with padded(count, en.shape[1], start, noise):
        f0, energy = model.predictor.F0Ntrain(en.transpose(0, 2, 1), style[:, 128:])
        out = model.decoder(asr.transpose(0, 2, 1), f0, energy, style[:, :128])[0, 0]
    return [mx.where(mx.arange(out.shape[0]) < SAMPLES_A_FRAME * count, out, 0.0)]
