# /// script
# requires-python = ">=3.14"
# dependencies = ["gguf>=0.19", "mlx==0.32.5", "numpy>=2", "protobuf>=7.36.2", "sentencepiece>=0.2", "soundfile>=0.13"]
# ///
"""Regenerate `artifacts/`: the sound pipeline as one function, its prompt template and its vocabulary.

`text2audio.mlx`: tokens zero-padded to 256, their mask, noise (8, 256, frames) -> sound (samples, 2) at 44.1 kHz,
  traced once per sound length
`text2audio.prompt`: the prompt template, which is the description alone
`text2audio.vocab.gguf`: the tokenizer's vocabulary, for llama.cpp

The check compares the sound with the file the project's own script writes for the same seed, within 3%.
"""

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import soundfile as sf

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from meshml import linked
from standalone import pinned, vocabulary
from standalone.checks import require, run_export
from standalone.exported import imported, relative_error, tracing

ARTIFACTS = HERE / "artifacts"
WEIGHTS = HERE / "weights" / "MLX"
CODE = pinned.unpacked(HERE, "stable-audio-3") / "optimized" / "mlx"
sys.path.insert(0, str(CODE))
from models.defs import sa3_pipeline, same_s_decoder
from models.defs.dit_mlx import load_dit
from models.defs.t5gemma_mlx import T5Gemma

LENGTHS = (1, 2, 5, 10, 20)  # Seconds
PROMPT = "A heavy wooden door slams shut in an empty hall"
STEPS = 8
RATE = 44100
FRAME = 4096  # Samples per latent frame
TOKENS = 256
CHANNELS = 256


def frames(seconds: int) -> int:
    return math.ceil(seconds * RATE / FRAME)


def encoder() -> T5Gemma:
    return T5Gemma.from_npz(str(WEIGHTS / "t5gemma_f16.npz"))


def inputs(encoder: T5Gemma, seconds: int) -> tuple[mx.array, mx.array, mx.array]:
    """The prompt's tokens and mask, and noise drawn as the project's script draws it for seed 0"""
    keys, key = [mx.random.key(0)], mx.random.key(1)
    for _ in range(STEPS - 1):
        key, sub = mx.random.split(key)
        keys.append(sub)
    noise = [mx.random.normal((1, CHANNELS, frames(seconds)), dtype=mx.float16, key=key) for key in keys]
    return *encoder.tokenize([PROMPT], max_len=TOKENS), mx.concatenate(noise)


def export() -> None:
    describer = encoder()
    model = load_dit(str(WEIGHTS / "dit_sm-sfx_f16.npz"), dtype=mx.float16)
    padding, embedded = sa3_pipeline.load_conditioner_from_npz(str(WEIGHTS / "dit_sm-sfx_f16.npz"), prefix="cond.")
    # The decoder runs at 32 bits: at 16 its attention cancels to noise.
    decoder = same_s_decoder.load_model(weights_path=str(WEIGHTS / "same_s_decoder_f32.npz"), dtype=mx.float32)
    sigmas = sa3_pipeline.build_pingpong_schedule(STEPS).tolist()
    lengths = {frames(s): (s, mx.contiguous(embedded(s).astype(mx.float16))) for s in LENGTHS}
    padding = padding.astype(mx.float16)
    mx.eval(list(lengths.values()), padding)

    # The project's sampler draws noise as it goes. Here all of the noise is an input.
    def sound(ids: mx.array, mask: mx.array, noise: mx.array) -> mx.array:
        count = noise.shape[2]
        seconds, length = lengths[count]
        described = describer.encoder(ids, mask).astype(mx.float16)
        described = sa3_pipeline.apply_prompt_padding(described, mask, padding)
        read = mx.concatenate([described, length], axis=1)
        x = noise[:1]
        for step in range(STEPS):
            now, then = sigmas[step], sigmas[step + 1]
            clean = x - now * model(x, mx.full((1,), now, dtype=mx.float16), read, length[:, 0, :])
            x = (1 - then) * clean + then * noise[step + 1 : step + 2] if step < STEPS - 1 else clean
        # The decoder reads an even count of frames, so a short sound decodes in windows of two, with two around.
        window = 8 if count > 12 else 2
        patches = same_s_decoder.decode_chunked(decoder, x.astype(mx.float32), window, 2)
        audio = sa3_pipeline.patched_decode(patches)[0, :, : seconds * RATE]
        return mx.clip(audio.T, -1.0, 1.0).astype(mx.float32)

    with tracing(ARTIFACTS / "text2audio.mlx", sound, describer.encoder, model, decoder) as trace:
        for seconds in LENGTHS:
            trace(*inputs(describer, seconds))
    (ARTIFACTS / "text2audio.prompt").write_text("{prompt}")
    vocabulary.write_sentencepiece(HERE / "weights" / "tokenizer.model", ARTIFACTS / "text2audio.vocab.gguf")


def check() -> None:
    # Where the project's script reads the weights
    weights = CODE / "models" / "mlx"
    weights.mkdir(parents=True, exist_ok=True)
    for file in WEIGHTS.glob("*.npz"):
        linked(weights / file.name, file.resolve())
    function, describer = imported(ARTIFACTS / "text2audio.mlx"), encoder()
    with tempfile.TemporaryDirectory() as scratch:
        for seconds in LENGTHS:
            # The script prompts at the terminal for any option not given.
            script = [sys.executable, "scripts/sa3_mlx.py", "--dit", "sm-sfx", "--decoder", "same-s", "--seed", "0"]
            script += ["--prompt", PROMPT, "--seconds", str(seconds), "--out", f"{scratch}/theirs.wav"]
            subprocess.run(script, check=True, cwd=CODE, stdin=subprocess.DEVNULL)
            theirs, _ = sf.read(f"{scratch}/theirs.wav", dtype="float32")
            require({f"{seconds} s": relative_error(function(*inputs(describer, seconds))[0], theirs)}, 0.03)


if __name__ == "__main__":
    run_export(__doc__, export, check)
