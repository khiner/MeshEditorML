# /// script
# requires-python = ">=3.14"
# dependencies = ["gguf>=0.19", "mflux==0.24.0", "mlx==0.32.5", "numpy>=2", "pillow>=11"]
# ///
"""Regenerate `artifacts/`, with NODE being `text2image` and `image-edit`.

* `flux2-klein.mlx`, linked as `NODE.mlx`: a prompt's tokens padded to 512 with 151643, their mask and (1, 128, 64, 64)
  bfloat16 noise -> (1024, 1024, 3) float32 in [0, 1], color encoded for display. A fourth input, the image to edit
  as (1, 3, 1024, 1024) floats in [-1, 1], selects the edit pipeline.
* `NODE.prompt`: the prompt template, with `{prompt}` for the prompt.
* `NODE.vocab.gguf`: the tokenizer's vocabulary, for llama.cpp.

The check compares each pipeline's image with the Python pipeline's from the same tokens and noise, within 1%.
"""

import sys
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mflux.models.common.config.config import Config
from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
from mflux.models.flux2.model.flux2_text_encoder.prompt_encoder import Flux2PromptEncoder
from mflux.models.flux2.variants import Flux2Klein, Flux2KleinEdit
from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers
from mflux.utils.image_util import ImageUtil

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from meshml import linked
from standalone import vocabulary
from standalone.checks import require, run_export
from standalone.exported import imported, relative_error, tracing

import native

ARTIFACTS = HERE / "artifacts"
WEIGHTS = HERE / "weights"
FUNCTION = ARTIFACTS / "flux2-klein.mlx"
SIDE = 1024
TOKENS = 512
# The model is distilled to four steps without guidance.
STEPS = 4
# 8 bits per weight takes about half the memory of 16.
BITS = 8


def load(kind):
    return kind(model_path=str(WEIGHTS), quantize=BITS)


def noise() -> mx.array:
    """What mflux draws for seed 0"""
    return mx.random.normal((1, 128, SIDE // 16, SIDE // 16), key=mx.random.key(0)).astype(mx.bfloat16)


def pipeline(net):
    scheduler = Config(
        model_config=net.model_config,
        num_inference_steps=STEPS,
        height=SIDE,
        width=SIDE,
        guidance=1.0,
        scheduler="flow_match_euler_discrete",
    ).scheduler
    transformer, vae = net.transformer, net.vae
    native.in_float16(vae)

    def run(
        input_ids: mx.array, attention_mask: mx.array, noise: mx.array, picture: mx.array | None = None
    ) -> mx.array:
        embeds = net.text_encoder.get_prompt_embeds(
            input_ids=input_ids, attention_mask=attention_mask, hidden_state_layers=(9, 18, 27)
        )
        text = transformer.context_embedder(embeds)
        ids = [Flux2PromptEncoder.prepare_text_ids(embeds), Flux2LatentCreator.prepare_grid_ids(noise, t_coord=0)]
        latents = Flux2LatentCreator.pack_latents(noise)
        reference = []
        if picture is not None:
            # The image to edit, as latents marked as a first reference
            encoded = Flux2LatentCreator.patchify_latents(native.encode(vae, picture))
            encoded = _Flux2KleinEditHelpers.bn_normalize_vae_encoded_latents(encoded, vae=vae)
            reference = [transformer.x_embedder(Flux2LatentCreator.pack_latents(encoded).astype(latents.dtype))]
            ids.append(Flux2LatentCreator.prepare_grid_ids(encoded, t_coord=10))
        turn = native.turn(transformer, mx.concatenate(ids, axis=1)[0])
        for step in range(STEPS):
            image = mx.concatenate([transformer.x_embedder(latents), *reference], axis=1)
            predicted = native.flow(transformer, image, text, scheduler.timesteps[step], turn)
            predicted = predicted[:, : latents.shape[1]]
            latents = scheduler.step(noise=predicted, timestep=step, latents=latents, sigmas=scheduler.sigmas)
        side = SIDE // 16
        packed = latents.reshape(1, side, side, latents.shape[-1]).transpose(0, 3, 1, 2)
        decoded = native.decode(vae, vae.unpack_packed_latents(packed))
        return mx.clip(decoded[0] / 2 + 0.5, 0, 1).astype(mx.float32)

    return run


def tokens_of(net, prompt: str) -> tuple[mx.array, mx.array]:
    tokens = net.tokenizers["qwen3"].tokenize(prompt=prompt, max_length=TOKENS)
    return tokens.input_ids, tokens.attention_mask


def export() -> None:
    # The edit model has the same weights and one more input, so it serves both pipelines.
    net = load(Flux2KleinEdit)
    inputs = (*tokens_of(net, "a duck"), noise())
    with tracing(FUNCTION, pipeline(net), net.text_encoder, net.transformer, net.vae) as trace:
        trace(*inputs)
        trace(*inputs, mx.zeros((1, 3, SIDE, SIDE)))
    tokenizer = net.tokenizers["qwen3"].tokenizer
    marked = tokenizer.apply_chat_template(
        [{"role": "user", "content": "{prompt}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    for node in ("text2image", "image-edit"):
        linked(ARTIFACTS / f"{node}.mlx", FUNCTION.name)
        (ARTIFACTS / f"{node}.prompt").write_text(marked)
        vocabulary.write(WEIGHTS / "tokenizer" / "tokenizer.json", ARTIFACTS / f"{node}.vocab.gguf")


def check() -> None:
    function, pictures, errors = imported(FUNCTION), [], {}
    with tempfile.TemporaryDirectory() as scratch:
        file = Path(scratch) / "image.png"
        # The second pipeline edits the first one's image.
        for kind, prompt, given in (
            (Flux2Klein, "A yellow rubber duck on a white table, studio photograph.", {}),
            (Flux2KleinEdit, "Make the duck blue.", {"image_paths": [file]}),
        ):
            net = load(kind)
            image = net.generate_image(0, prompt, STEPS, height=SIDE, width=SIDE, **given).image.convert("RGB")
            tokens = tokens_of(net, prompt)
            del net
            ours = function(*tokens, noise(), *pictures)[0]
            errors[f"{kind.__name__}'s image"] = relative_error(ours, np.asarray(image, np.float32) / 255)
            image.save(file)
            pictures = [ImageUtil.to_array(image)]
    require(errors, 0.01)


if __name__ == "__main__":
    run_export(__doc__, export, check)
