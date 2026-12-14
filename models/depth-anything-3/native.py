"""Depth Anything 3 Base in MLX, without the decoder's ray branch. Weights keep the upstream checkpoint's names."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from standalone.layers import (
    HEAD,
    PATCH,
    attended,
    conv,
    dinov2_block,
    dinov2_positions,
    dinov2_tokens,
    layer_norm,
    linear,
    loaded,
    upsampled,
    view_plane,
)

# From upstream's configs/da3-base.yaml. START is the first block with camera tokens, q/k norm and rotary positions.
BLOCKS, START = 12, 4
OUT = (5, 7, 9, 11)
# Image count from which upstream chooses the reference image instead of taking the first
CHOOSES_FROM = 3


def load(weights: Path, dtype: mx.Dtype, sizes) -> dict[str, mx.array]:
    """`sizes` are the (height, width) of the images it will read, multiples of PATCH."""
    held = {
        name.removeprefix("model.").replace("backbone.pretrained.", "backbone."): value
        for name, value in mx.load(str(weights)).items()
        if "_aux" not in name
    }
    for height, width in sizes:
        rows, cols = height // PATCH, width // PATCH
        held[f"positions.{rows}x{cols}"] = dinov2_positions(held["backbone.pos_embed"], rows, cols)
    return loaded(held, dtype)


def view_embedding(rows: int, cols: int, channels: int, dtype: mx.Dtype) -> mx.array:
    """The decoder's position embedding, (rows, cols, channels)."""
    omega = 100.0 ** (mx.arange(channels // 4) / -(channels // 4))
    across, down = (
        0.1 * mx.concatenate([mx.sin(at[:, None] * omega), mx.cos(at[:, None] * omega)], axis=-1).astype(dtype)
        for at in view_plane(rows, cols)
    )
    shape = (rows, cols, channels // 2)
    return mx.concatenate([mx.broadcast_to(across, shape), mx.broadcast_to(down[:, None], shape)], axis=-1)


def resize(x: mx.array, size: tuple[int, int]) -> mx.array:
    """Bilinear, with aligned corners."""
    for axis, count in zip((1, 2), size, strict=True):
        last = x.shape[axis] - 1
        at = mx.arange(count) * (last / (count - 1))
        low = mx.floor(at).astype(mx.int32)
        share = mx.expand_dims((at - low).astype(x.dtype), tuple(range(1, 4 - axis)))
        a, b = mx.take(x, low, axis=axis), mx.take(x, mx.minimum(low + 1, last), axis=axis)
        x = a + (b - a) * share
    return x


def rope(positions: mx.array, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
    """Cosines and sines, (tokens, 2, 1, 16) each: half of a head's channel pairs turn by a token's row, the others
    by its column."""
    angles = positions[:, :, None, None] * 100.0 ** (mx.arange(16) / -16)
    return mx.cos(angles).astype(dtype), mx.sin(angles).astype(dtype)


def turned(x: mx.array, rope: tuple[mx.array, mx.array]) -> mx.array:
    cos, sin = rope
    a, b = mx.split(x.reshape(*x.shape[:-1], 2, 2, 16), 2, axis=-2)
    return mx.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-2).reshape(x.shape)


def backbone(w: dict, images: mx.array, cameras: mx.array | None) -> tuple[list[mx.array], mx.array]:
    """Return four (views, patches, 1536) feature maps and the last one's (views, 1536) camera tokens."""
    views, rows, cols = images.shape[0], images.shape[1] // PATCH, images.shape[2] // PATCH
    x = dinov2_tokens(w, "backbone", images, w[f"positions.{rows}x{cols}"])
    _, tokens, width = x.shape
    # The camera token sits at (0, 0). Patches start at (1, 1), and all sit there in the blocks across views.
    grid = mx.stack(mx.meshgrid(mx.arange(rows), mx.arange(cols), indexing="ij"), axis=-1).reshape(-1, 2)
    local_rope = rope(mx.pad(grid + 1, ((1, 0), (0, 0))), x.dtype)
    shared_rope = rope(mx.tile(mx.minimum(mx.arange(tokens), 1)[:, None], (views, 2)), x.dtype)
    features, local, chosen = [], x, mx.array(0)
    for i in range(BLOCKS):
        name = f"backbone.blocks.{i}"
        if i == START - 1 and cameras is None and views >= CHOOSES_FROM:
            # Upstream chooses the reference one block before the camera tokens go in.
            chosen = reference_of(x[:, 0])
        if i == START:
            if cameras is None:
                is_reference = (mx.arange(views) == chosen)[:, None]
                cameras = mx.where(is_reference, *w["backbone.camera_token"][0])
            x = mx.concatenate([cameras[:, None], x[:, 1:]], axis=1)
        across = i >= START and i % 2 == 1

        def placed(q, k, v, name=name, rope=shared_rope if across else local_rope):
            q, k = (layer_norm(w, f"{name}.attn.{part}_norm", t, 1e-5) for part, t in (("q", q), ("k", k)))
            return attended(turned(q, rope), turned(k, rope), v)

        x = x.reshape(1, -1, width) if across else x
        x = dinov2_block(w, name, x, width // HEAD, attended if i < START else placed).reshape(views, tokens, width)
        local = local if across else x
        if i in OUT:
            features.append(mx.concatenate([local, layer_norm(w, "backbone.norm", x, 1e-5)], axis=-1)[:, 1:])
    return features, mx.concatenate([local[:, 0], x[:, 0]], axis=-1)


def reference_of(first: mx.array) -> mx.array:
    """Upstream's choice: the image whose first token is nearest mid-range in similarity to the others, norm and
    variance."""
    views = first.shape[0]
    first = first.astype(mx.float32)
    length = mx.linalg.norm(first, axis=-1)
    unit = first / length[:, None]
    alike = ((unit @ unit.T) - mx.eye(views)).sum(axis=-1) / (views - 1)
    spread = mx.var(unit, axis=-1, ddof=1)

    def placed(measure: mx.array) -> mx.array:
        return (measure - measure.min()) / (measure.max() - measure.min() + 1e-8)

    return mx.argmin(sum(mx.abs(placed(measure) - 0.5) for measure in (alike, length, spread)))


def head(w: dict, features: list[mx.array], rows: int, cols: int) -> tuple[mx.array, mx.array]:
    def residual(name: str, x: mx.array) -> mx.array:
        return conv(w, f"{name}.conv2", nn.relu(conv(w, f"{name}.conv1", nn.relu(x)))) + x

    def embedded(x: mx.array) -> mx.array:
        return x + view_embedding(*x.shape[1:], x.dtype)

    # The four stages, at 4x, 2x, 1x and 0.5x the patch grid
    stages = []
    for i, feature in enumerate(features):
        x = layer_norm(w, "head.norm", feature, 1e-5).reshape(-1, rows, cols, feature.shape[-1])
        x = embedded(conv(w, f"head.projects.{i}", x))
        if i < 2:
            x = upsampled(w, f"head.resize_layers.{i}", x)
        elif i == 3:
            x = conv(w, "head.resize_layers.3", x, stride=2)
        stages.append(conv(w, f"head.scratch.layer{i + 1}_rn", x))
    sizes = [(8 * rows, 8 * cols), *(stage.shape[1:3] for stage in stages)]
    x = 0
    for i in (3, 2, 1, 0):
        name = f"head.scratch.refinenet{i + 1}"
        x = stages[i] if i == 3 else x + residual(f"{name}.resConfUnit1", stages[i])
        x = conv(w, f"{name}.out_conv", resize(residual(f"{name}.resConfUnit2", x), sizes[i]))
    x = embedded(resize(conv(w, "head.scratch.output_conv1", x), (rows * PATCH, cols * PATCH)))
    x = conv(w, "head.scratch.output_conv2.2", nn.relu(conv(w, "head.scratch.output_conv2.0", x)))
    return mx.exp(x[..., 0]), mx.exp(x[..., 1]) + 1


def camera(w: dict, token: mx.array) -> mx.array:
    for layer in (0, 2):
        token = nn.relu(linear(w, f"cam_dec.backbone.{layer}", token))
    token = token.astype(mx.float32)
    fov = nn.relu(linear(w, "cam_dec.fc_fov.0", token))
    return mx.concatenate([linear(w, "cam_dec.fc_t", token), linear(w, "cam_dec.fc_qvec", token), fov], axis=-1)


def camera_tokens(w: dict, cameras: mx.array) -> mx.array:
    x = linear(w, "cam_enc.pose_branch.fc2", nn.gelu(linear(w, "cam_enc.pose_branch.fc1", cameras)))
    x = layer_norm(w, "cam_enc.token_norm", x, 1e-5)[None]
    for i in range(4):
        x = dinov2_block(w, f"cam_enc.trunk.{i}", x, 16, eps=1e-5)
    return layer_norm(w, "cam_enc.trunk_norm", x, 1e-5)[0]


def geometry(w: dict, images: mx.array, cameras: mx.array | None = None) -> tuple[mx.array, mx.array, mx.array]:
    tokens = None if cameras is None else camera_tokens(w, cameras.astype(w["backbone.cls_token"].dtype))
    features, last = backbone(w, images, tokens)
    depth, confidence = head(w, features, images.shape[1] // PATCH, images.shape[2] // PATCH)
    return depth.astype(mx.float32), confidence.astype(mx.float32), camera(w, last)
