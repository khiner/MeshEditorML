# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx==0.32.5", "numpy<2.4", "onnx==1.24.0", "onnxruntime==1.32.0"]
# ///
"""Regenerate `artifacts/` for the weights of facial shapes from speech.

* `speech2face.sound.mlx`: (4, 16000) samples at 16 kHz, a row per window -> (4, 30, 256). Windows start half a
  second apart. A window's 30 keys, at 60 a second, are of its middle half.
* `speech2face.motion.mlx`: a window's (30, 256) of those, (1, 3) with a one at the identity, (30, 10) strengths of the
  emotions, (2, 2, 256) state, of zeros for the first window -> (30, 512) for the skin, (30, 512) for the tongue,
  (30, 15) coordinates of five points of the lower teeth in cm, (30, 4) angles of the eyes in degrees, the next
  window's state.
* `speech2face.IDENTITY.face`: float32. For the skin (39 shapes, two regions) and then the tongue (16, one): a
  smoothing rate per region, the temporal factor, a multiplier and an offset per shape, the matrix A, and (shapes, 514)
  products per region. Shapes are in the order of the released `poseNames`, without those its solve leaves out.

With h a key's 512 for the part and s the strength, a region's products with (s h, s, 1) are smoothed twice over the
keys by `y += rate (x - y)` from the first key. b is their sum over the regions, plus the temporal factor times the
last key's solution. The solution is the x in [0, 1], with `mouthClose` at most `jawOpen`, that minimizes
x A x / 2 - b x.

The check compares the vertices with the ONNX file's over 16 windows of a recording: `native.py` on the CPU within
1e-4, and the exported function within 0.05.
"""

import sys
import wave
from functools import partial
from pathlib import Path

import mlx.core as mx
import numpy as np
import onnxruntime

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone.checks import require, run_export
from standalone.exported import imported, tracing

import native

ARTIFACTS, WEIGHTS = HERE / "artifacts", HERE / "weights"
STATE = (2, native.LAYERS, native.HIDDEN)
# The sound layers take a quarter of the time per window at four windows a call, and eight need 180 MB more memory.
WINDOWS = 4
EMOTIONS = {"no emotion": None, "anger": 1, "joy": 6}


def export() -> None:
    weights = native.original(WEIGHTS / "network.onnx")
    ARTIFACTS.mkdir(exist_ok=True)
    sound, motion = native.sound_weights(weights, mx.float16), native.folded(weights)
    with tracing(ARTIFACTS / "speech2face.sound.mlx", partial(native.sound, sound), sound) as trace:
        trace(mx.zeros((WINDOWS, native.WINDOW)))
    with tracing(ARTIFACTS / "speech2face.motion.mlx", partial(native.motion, motion), motion) as trace:
        trace(mx.zeros((native.KEYS, native.HIDDEN)), *given(0, None), mx.zeros(STATE))
    for identity in native.IDENTITIES:
        native.solver(WEIGHTS, weights, identity).tofile(ARTIFACTS / f"speech2face.{identity.lower()}.face")


def given(identity: int, emotion: int | None) -> tuple[mx.array, mx.array]:
    strengths = np.zeros((native.KEYS, native.EMOTIONS), np.float32)
    if emotion is not None:
        strengths[:, emotion] = 1
    return mx.array(np.eye(len(native.IDENTITIES), dtype=np.float32)[[identity]]), mx.array(strengths)


def recording() -> np.ndarray:
    """Sixteen windows of a recording with a second of silence before it and four after it"""
    with wave.open(str(WEIGHTS / "speech/audio_4sec_16k_s16le.wav")) as file:
        samples = np.frombuffer(file.readframes(file.getnframes()), np.int16).astype(np.float32) / 32768
    samples = np.pad(samples, (native.WINDOW, 4 * native.WINDOW))
    return np.lib.stride_tricks.sliding_window_view(samples, native.WINDOW)[:: native.STRIDE][:16]


def check() -> None:
    windows, weights = recording(), native.original(WEIGHTS / "network.onnx")
    session = onnxruntime.InferenceSession(WEIGHTS / "network.onnx", providers=["CPUExecutionProvider"])
    noise, middle = native.noise(), slice((native.ALL_KEYS - native.KEYS) // 2, (native.ALL_KEYS + native.KEYS) // 2)

    def theirs(who: mx.array, felt: mx.array) -> np.ndarray:
        state, keys = np.zeros((2, native.LAYERS, 1, native.HIDDEN), np.float32), []
        for window in windows:
            inputs = {"window": window[None], "identity": np.array(who), "emotion": np.array(felt)[None]}
            values, state = session.run(None, inputs | {"input_latents": state, "noise": noise})
            keys.append(values[0, middle])
        return np.stack(keys)

    def ours(sound, motion, who: mx.array, felt: mx.array) -> np.ndarray:
        state, keys = mx.zeros(STATE), []
        for heard in mx.concatenate([sound(mx.array(held)) for held in windows.reshape(-1, WINDOWS, native.WINDOW)]):
            skin, tongue, gum, eye, state = motion(heard, who, felt, state)
            values = [np.array(part) for part in (skin, tongue, gum, eye)]
            for i, part in enumerate(("skin", "tongue")):
                head = f"{native.HEADS[part]}.2"
                values[i] = native.SCALES[part] * (values[i] @ weights[f"{head}.weight"].T + weights[f"{head}.bias"])
            keys.append(np.concatenate(values, axis=1))
        return np.stack(keys)

    with mx.stream(mx.cpu):
        full = (
            partial(native.sound, native.sound_weights(weights, mx.float32)),
            partial(native.motion, native.folded(weights)),
        )
    sound, motion = (imported(ARTIFACTS / f"speech2face.{name}.mlx") for name in ("sound", "motion"))
    errors = {"native": {}, "exported": {}}
    for i, identity in enumerate(native.IDENTITIES):
        for name, emotion in EMOTIONS.items():
            who, felt = given(i, emotion)
            expected = theirs(who, felt)
            with mx.stream(mx.cpu):
                found = {"native": ours(*full, who, felt)}
            found["exported"] = ours(lambda held: sound(held)[0], motion, who, felt)
            for kind, values in found.items():
                values = native.split(values)
                for part, wanted in native.split(expected).items():
                    worst = max(
                        np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(values[part], wanted, strict=True)
                    )
                    errors[kind][f"{kind}, {identity}, {name}, {part}, worst window"] = worst
    require(errors["native"], 1e-4)
    require(errors["exported"], 0.05)


if __name__ == "__main__":
    run_export(__doc__, export, check)
