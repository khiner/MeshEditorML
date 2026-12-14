# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["kokoro-mlx==0.1.4", "mlx==0.32.5", "numpy<2.4"]
# ///
"""Regenerate `artifacts/` for text-to-speech from espeak-ng phonemes.

* `text2speech.text.mlx`: (1, T) tokens, count, (1, 256) style -> (T,) unrounded frames, (T, 640), (T, 512).
* `text2speech.speech.mlx`: (1, F, 640), (1, F, 512), count, style, (1, 9) phases in [0, 1) with a zero first,
  (1, 600 F, 9) normal noise -> (600 F,) samples.
* `text2speech.vocab`: one line per phoneme, as the token, a tab and the phoneme.
* `text2speech.VOICE.voice`: float32, one style of 256 for each token count up to 510.

T and F are the traced sizes in `native.py`. Inputs are padded to one, and the count is the real length.
The check compares each function with `native.py`, within 1e-4, and `native.py` with hexgrad's PyTorch model from
`reference.py`: equal frames per token, spectra within 3 dB.
"""

import sys
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
from kokoro_mlx import KokoroTTS

import native

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import reference_run, require, run_export
from standalone.exported import departure, imported, tracing

ARTIFACTS = HERE / "artifacts"


def load() -> tuple:
    tts = KokoroTTS.from_pretrained(str(HERE / "weights"))
    return tts._model, tts._voices


def spectrum(audio: np.ndarray) -> np.ndarray:
    frames = np.lib.stride_tricks.sliding_window_view(audio, 1024)[::512] * np.hanning(1024)
    return 20 * np.log10(np.abs(np.fft.rfft(frames)) + 1e-3)


def export() -> None:
    model, voices = load()
    style, count = mx.zeros((1, 256)), mx.array(2)
    with tracing(ARTIFACTS / "text2speech.text.mlx", partial(native.text, model), model) as trace:
        for tokens in native.TOKENS:
            trace(mx.zeros((1, tokens), mx.int32), count, style)
    with tracing(ARTIFACTS / "text2speech.speech.mlx", partial(native.speech, model), model) as trace:
        for frames in native.FRAMES:
            features = mx.zeros((1, frames, 640)), mx.zeros((1, frames, 512))
            noise = mx.zeros((1, frames * native.SAMPLES_A_FRAME, native.HARMONICS))
            trace(*features, count, style, mx.zeros((1, native.HARMONICS)), noise)
    lines = [f"{token}\t{phoneme}\n" for phoneme, token in sorted(model.vocab.items(), key=lambda item: item[1])]
    (ARTIFACTS / "text2speech.vocab").write_text("".join(lines))
    for name in voices.list_voices():
        np.array(voices.load_voice(name), np.float32).tofile(ARTIFACTS / f"text2speech.{name}.voice")


def check() -> None:
    model, voices = load()
    text, speech = partial(native.text, model), partial(native.speech, model)
    reference = reference_run(HERE)
    tokens = [model.vocab[p] for p in str(reference["phonemes"]) if p in model.vocab]
    style = voices.get_style(voices.load_voice(str(reference["voice"])), len(tokens))
    count = len(tokens) + 2
    size = next(size for size in native.TOKENS if size >= count)
    given = mx.array([[0, *tokens, 0] + [0] * (size - count)], mx.int32), mx.array(count), style
    length, *read = text(*given)
    durations = np.maximum(np.round(np.array(length[:count])), 1).astype(int)
    require({"frames": np.abs(durations - reference["durations"]).sum()}, 0)

    token_of = np.repeat(np.arange(count), durations)
    frames = next(size for size in native.FRAMES if size >= len(token_of))
    along = mx.array(np.pad(token_of, (0, frames - len(token_of))))
    start = mx.random.uniform(shape=(1, native.HARMONICS)) * (mx.arange(native.HARMONICS) > 0)
    noise = mx.random.normal(shape=(1, frames * native.SAMPLES_A_FRAME, native.HARMONICS))
    speaking = *(part[along][None] for part in read), mx.array(len(token_of)), style, start, noise
    errors = {
        "text": departure(imported(ARTIFACTS / "text2speech.text.mlx"), text, *given),
        "speech": departure(imported(ARTIFACTS / "text2speech.speech.mlx"), speech, *speaking),
    }
    require(errors, 1e-4)
    # Audio is compared by spectrum because the vocoder's noise differs per run.
    ours = np.array(speech(*speaking)[0])[: len(token_of) * native.SAMPLES_A_FRAME]
    require({"spectrum in dB": np.abs(spectrum(ours) - spectrum(reference["audio"])).mean()}, 3)


if __name__ == "__main__":
    run_export(__doc__, export, check)
