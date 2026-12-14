"""Layers over a dict of weights, by their names in the original's PyTorch checkpoint."""

import math
from collections.abc import Callable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from standalone.exported import constant

# DINOv2's patch, position embedding grid and channels per attention head
PATCH, GRID, HEAD = 14, 37, 64
# ImageNet's mean and deviation
MEAN, DEVIATION = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def loaded(weights: dict, dtype: mx.Dtype | None = None) -> dict[str, mx.array]:
    """MLX stores a convolution's kernel as (out, spatial..., in), PyTorch as (out, in, spatial...). A transposed
    convolution's, which has a side of 2 or 4 in these models, is (in, out, spatial...) in PyTorch."""
    w = {}
    for name, value in weights.items():
        value = mx.array(value)
        if name.endswith("weight") and value.ndim > 2:
            value = mx.moveaxis(value, 0 if value.shape[2] in (2, 4) else 1, -1)
        w[name] = constant(value, dtype)
    return w


def linear(w: dict, name: str, x: mx.array) -> mx.array:
    weight, bias = w[f"{name}.weight"].T, w.get(f"{name}.bias")
    return x @ weight if bias is None else mx.addmm(bias, x, weight)


def layer_norm(w: dict, name: str, x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.layer_norm(x, w[f"{name}.weight"], w[f"{name}.bias"], eps)


def conv(w: dict, name: str, x: mx.array, stride: int = 1, padding: int | None = None) -> mx.array:
    """By default a kernel of side 3 is padded with zeros and any other is not."""
    kernel = w[f"{name}.weight"]
    padding = int(kernel.shape[1] == 3) if padding is None else padding
    out = mx.conv_general(x, kernel, stride=stride, padding=padding)
    return out + w[f"{name}.bias"] if f"{name}.bias" in w else out


def upsampled(w: dict, name: str, x: mx.array) -> mx.array:
    """A transposed convolution with its kernel's side as the stride."""
    kernel = w[f"{name}.weight"]
    return mx.conv_transpose2d(x, kernel, stride=kernel.shape[1]) + w[f"{name}.bias"]


def attended(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
    """(B, heads, N, C) each -> (B, N, heads * C)"""
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
    return mx.flatten(out.transpose(0, 2, 1, 3), -2)


def timestep(w: dict, time: mx.array) -> mx.array:
    """A flow model's embedding of a (1,) time."""
    waves = mx.expand_dims(time, 1).astype(mx.float32) * mx.exp(-math.log(10000) * mx.arange(128) / 128)
    waves = mx.concatenate([mx.cos(waves), mx.sin(waves)], axis=-1)
    return nn.silu(linear(w, "t_embedder.mlp.2", nn.silu(linear(w, "t_embedder.mlp.0", waves))))


def view_plane(rows: int, cols: int) -> list[mx.array]:
    """Texel positions across and down a view plane of diagonal two."""
    ends = [(count - 1) / math.hypot(rows, cols) for count in (cols, rows)]
    return [mx.linspace(-end, end, count) for end, count in zip(ends, (cols, rows), strict=True)]


def dinov2_positions(embedding: mx.array, rows: int, cols: int) -> np.ndarray:
    """The (1, 1 + GRID * GRID, C) position embedding for another grid: PyTorch's bicubic resampling by the scale
    (count + 0.1) / GRID."""

    def matrix(count: int) -> np.ndarray:
        at = (np.arange(count)[:, None] + 0.5) * GRID / (count + 0.1) - 0.5
        taps = np.floor(at) + np.arange(-1, 3)
        x = np.abs(at - taps)
        weights = np.where(x <= 1, (1.25 * x - 2.25) * x * x + 1, -0.75 * (((x - 5) * x + 8) * x - 4))
        out = np.zeros((count, GRID))
        np.add.at(out, (np.arange(count)[:, None], taps.clip(0, GRID - 1).astype(int)), weights)
        return out

    first, patches = np.split(np.array(embedding[0]), [1])
    patches = np.einsum("ym,mnc,xn->yxc", matrix(rows), patches.reshape(GRID, GRID, -1), matrix(cols), optimize=True)
    return np.concatenate([first, patches.reshape(rows * cols, -1)])[None]


def dinov2_tokens(w: dict, name: str, images: mx.array, positions: mx.array) -> mx.array:
    """(B, H, W, 3) images from 0 to 1 -> (B, 1 + H / PATCH * W / PATCH, C)"""
    images = (images - mx.array(MEAN, images.dtype)) / mx.array(DEVIATION, images.dtype)
    patches = conv(w, f"{name}.patch_embed.proj", images.astype(positions.dtype), stride=PATCH).flatten(1, 2)
    first = mx.broadcast_to(w[f"{name}.cls_token"], (patches.shape[0], 1, patches.shape[-1]))
    return mx.concatenate([first, patches], axis=1) + positions


def dinov2_block(
    w: dict, name: str, x: mx.array, heads: int, attend: Callable = attended, eps: float = 1e-6
) -> mx.array:
    qkv = linear(w, f"{name}.attn.qkv", layer_norm(w, f"{name}.norm1", x, eps))
    q, k, v = qkv.reshape(*x.shape[:2], 3, heads, -1).transpose(2, 0, 3, 1, 4)
    x = x + linear(w, f"{name}.attn.proj", attend(q, k, v)) * w[f"{name}.ls1.gamma"]
    h = nn.gelu(linear(w, f"{name}.mlp.fc1", layer_norm(w, f"{name}.norm2", x, eps)))
    return x + linear(w, f"{name}.mlp.fc2", h) * w[f"{name}.ls2.gamma"]
