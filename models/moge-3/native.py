"""MoGe-3's network in MLX, without its refiner, mirroring the model's PyTorch code."""

import mlx.core as mx
import mlx.nn as nn
from standalone import layers
from standalone.layers import HEAD, PATCH, layer_norm, linear

# Image texels per token. The encoder reads PATCH texels per token.
TEXELS = 16
# Traced token grids as (rows, columns)
GRIDS = ((42, 42), (36, 48), (48, 36), (32, 56), (56, 32))
# The encoder's blocks whose outputs are features
TAKEN = (5, 11, 17, 23)


def load(weights: dict) -> dict[str, mx.array]:
    w = layers.loaded(weights)
    for rows, cols in GRIDS:
        w[f"positions.{rows}x{cols}"] = layers.dinov2_positions(w["encoder.backbone.pos_embed"], rows, cols)
    for count in {count for grid in GRIDS for count in grid}:
        # A resize matrix is the resize of an identity.
        shrink = nn.Upsample(PATCH / TEXELS, mode="linear", antialias=True)
        w[f"resize.{count}"] = shrink(mx.eye(count * TEXELS)[None])[0]
    return {name: layers.constant(value, mx.float16) for name, value in w.items()}


def conv(w: dict, name: str, x: mx.array) -> mx.array:
    if w[f"{name}.weight"].shape[1] == 3:
        # Edge padding. `mx.pad` computes the same values in about twice the time.
        x = mx.concatenate([x[:, :1], x, x[:, -1:]], axis=1)
        x = mx.concatenate([x[:, :, :1], x, x[:, :, -1:]], axis=2)
    return layers.conv(w, name, x, padding=0)


def encoded(w: dict, image: mx.array, rows: int, cols: int) -> tuple[mx.array, mx.array]:
    """Image (1, rows * 16, cols * 16, 3) -> DINOv2 features (1, rows, cols, C), class token"""
    name = "encoder.backbone"
    x = mx.einsum("ab,nbdc,ed->naec", w[f"resize.{rows}"], image, w[f"resize.{cols}"])
    x = layers.dinov2_tokens(w, name, x, w[f"positions.{rows}x{cols}"])
    features = 0
    for i in range(TAKEN[-1] + 1):
        x = layers.dinov2_block(w, f"{name}.blocks.{i}", x, x.shape[-1] // HEAD)
        if i in TAKEN:
            out = layer_norm(w, f"{name}.norm", x)
            patches = out[:, 1:].reshape(1, rows, cols, -1)
            features = features + conv(w, f"encoder.output_projections.{TAKEN.index(i)}", patches)
    return features, out[:, 0]


def stack(w: dict, name: str, inputs: list[mx.array]) -> list[mx.array]:
    outputs, x = [], 0
    for level, feature in enumerate(inputs):
        x = x + conv(w, f"{name}.input_blocks.{level}", feature)
        block = 0
        while f"{name}.res_blocks.{level}.{block}.layers.2.weight" in w:
            b = f"{name}.res_blocks.{level}.{block}.layers"
            x = x + conv(w, f"{b}.5", nn.relu(conv(w, f"{b}.2", nn.relu(x))))
            block += 1
        out = f"{name}.output_blocks.{level}"
        outputs.append(conv(w, out, x) if f"{out}.weight" in w else x)
        if level < len(inputs) - 1:
            r = f"{name}.resamplers.{level}"
            if f"{r}.0.weight" in w:
                x = layers.upsampled(w, f"{r}.0", x)
            else:
                x = nn.Upsample(2, mode="linear")(x).astype(x.dtype)
            x = conv(w, f"{r}.1", x)
    return outputs


def geometry(w: dict, image: mx.array) -> list[mx.array]:
    """The outputs `export.py` describes."""
    rows, cols = image.shape[1] // TEXELS, image.shape[2] // TEXELS
    seen, token = encoded(w, image.astype(mx.float16), rows, cols)
    planes = [
        mx.stack(mx.meshgrid(*layers.view_plane(rows * 2**level, cols * 2**level)), axis=-1)[None].astype(seen.dtype)
        for level in range(5)
    ]
    shared = stack(w, "neck", [mx.concatenate([seen, planes[0]], axis=-1), *planes[1:]])
    normal, mask, xyz = (stack(w, f"{name}_head", shared)[-1][0] for name in ("normal", "mask", "points"))
    normal = normal / mx.maximum(mx.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    mask, xyz = mx.sigmoid(mask).astype(mx.float32), xyz.astype(mx.float32)
    z = mx.exp(xyz[..., 2:])
    for layer in (0, 2):
        token = nn.relu(linear(w, f"scale_head.{layer}", token))
    scale = mx.exp(linear(w, "scale_head.4", token).astype(mx.float32))[0, 0]
    mapped = normal.astype(mx.float32) * mx.array([0.5, -0.5, -0.5]) + 0.5
    return [mx.concatenate([mapped, mask], axis=-1), mx.concatenate([xyz[..., :2] * z, z, mask], axis=-1), scale]
