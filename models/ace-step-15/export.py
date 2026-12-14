# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "ace-step @ git+https://github.com/ACE-Step/ACE-Step-1.5@ca1e85fe9430179831e6bc6be790c332190a3866",
#     "gguf>=0.17",
#     "mlx==0.32.5",
#     "mlx-lm",
#     "numpy",
# ]
# ///
"""Regenerate `artifacts/`.

* `text2music.mlx`: (1, 192) tokens padded with 151643, their mask, (1, 25 S, 64) noise -> (samples, 2) float32, peak
  one decibel under full scale. Traced for each S in `SECONDS`, and the noise's length selects the trace.
* `text2music.prompt`: the prompt template, with `{prompt}` for the description and `{seconds}` for the length.
* `text2music.vocab.gguf`: the tokenizer's vocabulary, for llama.cpp.

The export compares the port at 32 bits with the Python pipeline, within 3%. The check compares the function, at 16
bits, with the pipeline from the same tokens and noise, within 70%, since rounding over eight steps gives a different
performance of the same piece.
"""

import json
import os
import sys
from functools import cache
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen3 import ModelArgs, Qwen3Model

import native

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import vocabulary
from standalone.checks import require, run_export
from standalone.exported import imported, relative_error, tracing

ARTIFACTS = HERE / "artifacts"
ENCODER = HERE / "weights" / "Qwen3-Embedding-0.6B"
SECONDS = (10, 20, 30, 60)
TOKENS = 192
DESCRIPTION = "A slow solo piano melody, warm and calm"
METAS = "- bpm: N/A\n- timesignature: N/A\n- keyscale: N/A\n- duration: {seconds} seconds\n"
# 16 bits halves the function's memory, and the autoencoder's audio stays close to its audio at 32.
DTYPE = mx.bfloat16
AUDIO_DTYPE = mx.float16


@cache
def pipeline():
    """The project's own Python pipeline."""
    os.environ["ACESTEP_CHECKPOINTS_DIR"] = str(HERE / "weights")
    from acestep.handler import AceStepHandler

    handler = AceStepHandler()
    status, ready = handler.initialize_service(project_root=str(HERE), config_path="acestep-v15-turbo", device="mps")
    if not ready:
        sys.exit(status)
    return handler


@cache
def generated(seconds: int) -> tuple[np.ndarray, mx.array, mx.array]:
    """The pipeline's audio for the description, without its planner, and the states and context its model read."""
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    params = GenerationParams(caption=DESCRIPTION, lyrics="[Instrumental]", instrumental=True, duration=seconds)
    result = generate_music(pipeline(), None, params, GenerationConfig(batch_size=1, use_random_seed=False, seeds=[0]))
    if not result.success:
        sys.exit(result.error)
    read = [result.extra_outputs[name] for name in ("encoder_hidden_states", "context_latents")]
    return result.audios[0]["tensor"].numpy().T, *(mx.array(array.float().numpy()) for array in read)


def template() -> str:
    from acestep.constants import DEFAULT_DIT_INSTRUCTION, SFT_GEN_PROMPT

    return SFT_GEN_PROMPT.format(DEFAULT_DIT_INSTRUCTION, "{prompt}", METAS)


def tokens(seconds: int) -> list[int]:
    return pipeline().text_tokenizer(template().format(prompt=DESCRIPTION, seconds=seconds))["input_ids"]


def compare(function, seconds: int, limit: float) -> None:
    ids = tokens(seconds)
    padding = TOKENS - len(ids)
    row = mx.array([ids + [pipeline().text_tokenizer.pad_token_id] * padding], mx.int64)
    mask = mx.array([[1] * len(ids) + [0] * padding], mx.int64)
    ours = function(row, mask, mx.random.normal((1, seconds * 25, 64), key=mx.random.key(0)))[0]
    require({f"{seconds} s": relative_error(ours, generated(seconds)[0])}, limit)


def export() -> None:
    handler = pipeline()
    encoder = Qwen3Model(ModelArgs.from_dict(json.loads((ENCODER / "config.json").read_text())))
    encoder.load_weights(str(ENCODER / "model.safetensors"))
    weight = handler.model.encoder.text_projector.weight.detach().float().cpu().numpy()
    projector = nn.Linear(*weight.T.shape, bias=False)
    projector.weight = mx.array(weight)
    parts = encoder, projector, handler.mlx_decoder, handler.mlx_vae
    # The lyric and timbre tokens precede the description's and are the same at every length.
    count = generated(SECONDS[0])[1].shape[1] - len(tokens(SECONDS[0]))

    def music(dtype: mx.Dtype, audio_dtype: mx.Dtype):
        for part in parts:
            part.set_dtype(audio_dtype if part is handler.mlx_vae else dtype)
        fixed = generated(SECONDS[0])[1][:, :count].astype(dtype)
        contexts = {seconds * 25: generated(seconds)[2].astype(dtype) for seconds in SECONDS}
        return native.music(*parts, fixed, contexts)

    exact = music(mx.float32, mx.float32)
    for seconds in SECONDS[:2]:
        compare(exact, seconds, 0.03)
    with tracing(ARTIFACTS / "text2music.mlx", music(DTYPE, AUDIO_DTYPE), *parts) as trace:
        for seconds in SECONDS:
            trace(*[mx.zeros((1, TOKENS), mx.int64)] * 2, mx.zeros((1, seconds * 25, 64)))
    # The tokenizer appends its end token to every text. The app's tokens include it only if the text names it.
    form = template() + handler.text_tokenizer.decode(tokens(SECONDS[0])[-1:])
    (ARTIFACTS / "text2music.prompt").write_text(form)
    vocabulary.write(ENCODER / "tokenizer.json", ARTIFACTS / "text2music.vocab.gguf")


def check() -> None:
    function = imported(ARTIFACTS / "text2music.mlx")
    for seconds in SECONDS:
        compare(function, seconds, 0.7)


if __name__ == "__main__":
    run_export(__doc__, export, check)
