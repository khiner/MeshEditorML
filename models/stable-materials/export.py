# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx==0.32.5", "numpy>=2"]
# ///
"""Regenerate `artifacts/`, with NODE being `text2material` and `image2material`.

* `stable-materials.mlx`, linked as `NODE.mlx`: a prompt, (4, 64, 64, 18) noise, one draw per step, and whether the maps
  tile (1,), 1 or 0 -> five float32 maps of 512x512 texels from 0 to 1: base color (512, 512, 3), encoded for display;
  the normal (512, 512, 3), mapped from [-1, 1], with x right, y up and z out of the surface; height, roughness and
  metallic (512, 512, 1). The prompt is (1, 77) tokens padded with the end token, or a (1, 224, 224, 3) image from 0 to
  1, encoded for display.
* `text2material.vocab`: the tokenizer, one token per line in id order.

The check compares each network, then the pipeline from both kinds of prompt with and without tiling, with the original
from the same noise. A tiling map's opposite edges must differ by no more than its neighboring rows and columns do.
The tiling maps differ more from the original's, which pads its latents where the convolutions here wrap around.
"""

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from meshml import linked
from standalone import clip
from standalone.checks import reference_run, require, run_export
from standalone.exported import imported, relative_error, tracing
from standalone.layers import loaded

import native

ARTIFACTS = HERE / "artifacts"
WEIGHTS = HERE / "weights"
FUNCTION = ARTIFACTS / "stable-materials.mlx"
TOKENS, END = 77, 49407
IMAGE = 224
LATENTS = (64, 64, 18)
SCALE = 0.18215
TIMESTEPS = (999, 759, 499, 259)
MAPS = ("basecolor", "normal", "height", "roughness", "metallic")


def alphas() -> np.ndarray:
    """The cumulative products of the training schedule."""
    return np.cumprod(1 - np.linspace(0.00085**0.5, 0.012**0.5, 1000) ** 2)


def networks(dtype: mx.Dtype = mx.float16) -> list[dict[str, mx.array]]:
    files = ("text_encoder/model", "vision_encoder/model", "unet_lcm/diffusion_pytorch_model")
    files = (*files, "vae/diffusion_pytorch_model")
    return [loaded(mx.load(str(WEIGHTS / f"{file}.safetensors")), dtype) for file in files]


def maps_of(decoded: mx.array) -> list[mx.array]:
    """(H, W, 9) from -1 to 1, the last unused -> the maps, from 0 to 1. The normal is stored without its z."""
    decoded = decoded.astype(mx.float32)
    xy = decoded[..., 3:5]
    squared = mx.sum(xy * xy, axis=-1, keepdims=True)
    normal = mx.concatenate([xy / mx.sqrt(mx.maximum(squared, 1)), mx.sqrt(mx.maximum(1 - squared, 0))], axis=-1)
    maps = (decoded[..., :3], normal, *(decoded[..., i : i + 1] for i in (5, 6, 7)))
    return [mx.clip(each / 2 + 0.5, 0, 1) for each in maps]


def pipeline(text: dict, vision: dict, unet: dict, vae: dict):
    kept = alphas()

    def run(prompt: mx.array, noise: mx.array, tile: mx.array) -> list[mx.array]:
        given = native.text_embedding(text, prompt) if prompt.ndim == 2 else native.image_embedding(vision, prompt)
        latents = noise[:1].astype(mx.float32)
        for step, timestep in enumerate(TIMESTEPS):
            # The first step sets the layout, which the original computes without tiling.
            wrap = tile if step else mx.zeros_like(tile)
            predicted = native.denoised(unet, latents, timestep, given, wrap).astype(mx.float32)
            alpha = float(kept[timestep])
            clean = (latents - (1 - alpha) ** 0.5 * predicted) / alpha**0.5
            # The consistency model's boundary condition
            time = 10.0 * timestep
            latents = clean * (time / (time**2 + 0.25) ** 0.5) + latents * (0.25 / (time**2 + 0.25))
            if step + 1 < len(TIMESTEPS):
                alpha = float(kept[TIMESTEPS[step + 1]])
                latents = alpha**0.5 * latents + (1 - alpha) ** 0.5 * noise[step + 1 : step + 2]
        return maps_of(native.decoded(vae, latents / SCALE, tile)[0])

    return run


def export() -> None:
    nets = networks()
    rest = (mx.zeros((4, *LATENTS)), mx.zeros((1,)))
    with tracing(FUNCTION, pipeline(*nets), *nets) as trace:
        trace(mx.zeros((1, TOKENS), mx.int32), *rest)
        trace(mx.zeros((1, IMAGE, IMAGE, 3)), *rest)
    for node in ("text2material", "image2material"):
        linked(ARTIFACTS / f"{node}.mlx", FUNCTION.name)
    clip.write_vocabulary(WEIGHTS / "tokenizer" / "tokenizer.json", ARTIFACTS / "text2material.vocab")


def last(array: np.ndarray) -> mx.array:
    """(B, C, H, W) -> (B, H, W, C)"""
    return mx.array(np.moveaxis(array, 1, -1))


def seam(values: np.ndarray) -> float:
    """The largest ratio of the mean difference across a pair of opposite edges to that between neighboring lines."""
    ratios = []
    for axis in (0, 1):
        steps = np.abs(np.diff(values, axis=axis, append=np.take(values, [0], axis))).mean(axis=(1 - axis, 2))
        ratios.append(steps[-1] / max(np.percentile(steps[:-1], 95), 1e-3))
    return float(max(ratios))


def check() -> None:
    theirs = reference_run(HERE)
    if tuple(theirs["timesteps"]) != TIMESTEPS or not np.allclose(theirs["alphas"], alphas(), rtol=1e-4):
        sys.exit("the original's schedule differs")
    text, vision, unet, vae = networks()
    noise = last(theirs["noise"])
    tokens = theirs["tokens0"]
    prompt = mx.array(np.pad(tokens, (0, TOKENS - len(tokens)), constant_values=END)[None], mx.int32)
    picture = last(theirs["image/tiled/pixels"]) * mx.array(native.DEVIATION) + mx.array(native.MEAN)
    errors = {
        "text encoder": relative_error(native.text_embedding(text, prompt), theirs["text/tiled/embedding"]),
        "image encoder": relative_error(native.image_embedding(vision, picture), theirs["image/tiled/embedding"]),
    }
    for way in ("tiled", "plain"):
        name = f"text/{way}"
        given = mx.array(theirs[f"{name}/embedding"])
        for step, timestep in enumerate(TIMESTEPS):
            wrap = mx.array([float(way == "tiled" and step > 0)])
            ours = native.denoised(unet, last(theirs[f"{name}/latents{step}"]), timestep, given, wrap)
            errors[f"U-Net, {way}, step {step}"] = relative_error(ours, last(theirs[f"{name}/predicted{step}"]))
        ours = native.decoded(vae, last(theirs[f"{name}/decoder_input"]), mx.zeros((1,)))
        errors[f"decoder, {way}"] = relative_error(ours, last(theirs[f"{name}/decoded"]))
    require(errors, 0.01)

    function, errors, seams = imported(FUNCTION), {"plain": {}, "tiled": {}}, {}
    for kind, given in (("text", prompt), ("image", picture)):
        for way, tile in (("plain", 0.0), ("tiled", 1.0)):
            for name, ours in zip(MAPS, function(given, noise, mx.array([tile])), strict=True):
                original = np.moveaxis(theirs[f"{kind}/{way}/{name}"], 0, -1)
                errors[way][f"{kind}, {way}, {name}, mean"] = float(np.abs(np.array(ours) - original).mean())
                if tile:
                    seams[f"{kind}, {name}, seam"] = seam(np.array(ours))
    require(errors["plain"], 0.01)
    require(errors["tiled"], 0.04)
    require(seams, 1.5)


if __name__ == "__main__":
    run_export(__doc__, export, check)
