"""StableMaterials' four networks over their weights in the original's names. Maps are (B, H, W, C).

A convolution reads its map's opposite edge past each edge, multiplied by `wrap`: 1 makes the result tile, and 0 is the
zero padding of the original without `tileable`.

MLX keeps freed arrays for reuse only up to the app's cache limit of 256 MB, and allocating a larger array again
costs more time than its layer. So a large map is convolved a strip of rows at a time, each strip after the one
before: MLX would otherwise run them side by side.
"""

import math

import mlx.core as mx
from mlx import nn
from standalone.layers import conv, layer_norm, linear

MEAN, DEVIATION = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
GROUPS = 32
WAVES = 320
# The most texels of a result that a 3x3 convolution computes as a matrix product of patches: faster than MLX's there
PATCHED = 1024
# The most values, texels times channels, in one strip of a convolution
STRIP = 2**21
# The narrowest head of MLX's attention kernel. A narrower one goes through the matrix of all scores, so it is padded.
FUSED = 64
# The model card's scale, which is not an input: see the README.
GUIDANCE = 10.0


def heads(x: mx.array, count: int) -> mx.array:
    return x.reshape(*x.shape[:2], count, -1).transpose(0, 2, 1, 3)


def attention(w: dict, names: tuple[str, ...], x: mx.array, given: mx.array, count: int, mask=None) -> mx.array:
    q, k, v = (heads(linear(w, name, part), count) for name, part in zip(names[:3], (x, given, given), strict=True))
    width = q.shape[-1]
    if width < FUSED:
        q, k, v = (mx.pad(part, [(0, 0)] * 3 + [(0, FUSED - width)]) for part in (q, k, v))
    out = mx.fast.scaled_dot_product_attention(q, k, v, scale=width**-0.5, mask=mask)[..., :width]
    return linear(w, names[3], out.transpose(0, 2, 1, 3).flatten(-2))


def clip_layers(w: dict, name: str, x: mx.array, count: int, mask=None) -> mx.array:
    """CLIP's transformer, whose head has 64 channels."""
    for i in range(count):
        layer = f"{name}.encoder.layers.{i}"
        names = tuple(f"{layer}.self_attn.{part}_proj" for part in ("q", "k", "v", "out"))
        h = layer_norm(w, f"{layer}.layer_norm1", x, 1e-5)
        x = x + attention(w, names, h, h, x.shape[-1] // 64, mask)
        h = linear(w, f"{layer}.mlp.fc1", layer_norm(w, f"{layer}.layer_norm2", x, 1e-5))
        x = x + linear(w, f"{layer}.mlp.fc2", h * mx.sigmoid(1.702 * h))
    return x


def text_embedding(w: dict, tokens: mx.array) -> mx.array:
    """(1, T) tokens, any after the first end token having no effect -> (1, 1, 768)"""
    at = tokens.shape[1]
    x = w["text_model.embeddings.token_embedding.weight"][tokens]
    x = clip_layers(w, "text_model", x + w["text_model.embeddings.position_embedding.weight"][:at], 12, "causal")
    # The end token has the highest id.
    last = mx.take_along_axis(x, mx.argmax(tokens, axis=1)[:, None, None], axis=1)
    return linear(w, "text_projection", layer_norm(w, "text_model.final_layer_norm", last, 1e-5))


def image_embedding(w: dict, image: mx.array) -> mx.array:
    """(1, 224, 224, 3) color from 0 to 1 -> (1, 1, 768)"""
    kernel = w["vision_model.embeddings.patch_embedding.weight"]
    x = ((image - mx.array(MEAN)) / mx.array(DEVIATION)).astype(kernel.dtype)
    x = conv(w, "vision_model.embeddings.patch_embedding", x, stride=kernel.shape[1]).flatten(1, 2)
    x = mx.concatenate([w["vision_model.embeddings.class_embedding"][None, None], x], axis=1)
    x = layer_norm(w, "vision_model.pre_layrnorm", x + w["vision_model.embeddings.position_embedding.weight"], 1e-5)
    x = clip_layers(w, "vision_model", x, 24)
    return linear(w, "visual_projection", layer_norm(w, "vision_model.post_layernorm", x[:, :1], 1e-5))


def group_norm(w: dict, name: str, x: mx.array, eps: float, silu: bool = False) -> mx.array:
    grouped = x.reshape(x.shape[0], -1, GROUPS, x.shape[-1] // GROUPS).transpose(0, 2, 1, 3)
    normed = mx.fast.layer_norm(grouped.flatten(2), None, None, eps).reshape(grouped.shape).transpose(0, 2, 1, 3)
    # Scaled before the reshape, which would copy the map.
    out = normed * w[f"{name}.weight"].reshape(GROUPS, -1) + w[f"{name}.bias"].reshape(GROUPS, -1)
    return (nn.silu(out) if silu else out).reshape(x.shape)


def convolved(w: dict, name: str, x: mx.array, stride: int = 1) -> mx.array:
    """A convolution without padding."""
    kernel = w[f"{name}.weight"]
    side = kernel.shape[1]
    rows, columns = ((count - side) // stride + 1 for count in x.shape[1:3])
    if side > 1 and rows * columns > PATCHED:
        return conv(w, name, x, stride, padding=0)
    ends = stride * (rows - 1) + 1, stride * (columns - 1) + 1
    patches = [x[:, i : i + ends[0] : stride, j : j + ends[1] : stride] for i in range(side) for j in range(side)]
    patches = patches[0] if side == 1 else mx.concatenate(patches, axis=-1)
    return mx.addmm(w[f"{name}.bias"], patches, kernel.reshape(kernel.shape[0], -1).T)


def repeated(x: mx.array, count: int) -> mx.array:
    """Each texel `count` times down and across."""
    b, h, w, c = x.shape
    return mx.broadcast_to(x[:, :, None, :, None], (b, h, count, w, count, c)).reshape(b, h * count, w * count, c)


def wrapped(w: dict, name: str, x: mx.array, wrap: mx.array, stride: int = 1, scale: int = 1) -> mx.array:
    """A 3x3 convolution of the map with each texel repeated `scale` times down and across."""
    wrap = wrap.astype(x.dtype)
    kernel = w[f"{name}.weight"]
    rows, size = x.shape[1], x.shape[1]
    row = scale * scale * x.shape[2] * max(kernel.shape[0], kernel.shape[-1])
    while stride == 1 and size > 1 and size * row > STRIP:
        size //= 2
    strips = []
    for start in range(0, rows, size):
        stop = min(start + size, rows)
        above, below = [x[:, -1:] * wrap] * (start == 0), [x[:, :1] * wrap] * (stop == rows)
        part = mx.concatenate([*above, x[:, max(start - 1, 0) : stop + 1], *below], axis=1)
        left = part[:, :, -1:] * wrap
        if strips:
            left = left + 0 * strips[-1][:, :1, :1, :1]
        part = mx.concatenate([left, part, part[:, :, :1] * wrap], axis=2)
        if scale > 1:
            part = repeated(part, scale)[:, scale - 1 : 1 - scale, scale - 1 : 1 - scale]
        strips.append(convolved(w, name, part, stride))
    return mx.concatenate(strips, axis=1)


def resnet(w: dict, name: str, x: mx.array, wrap: mx.array, eps: float, time: mx.array | None = None) -> mx.array:
    h = wrapped(w, f"{name}.conv1", group_norm(w, f"{name}.norm1", x, eps, silu=True), wrap)
    if time is not None:
        h = h + linear(w, f"{name}.time_emb_proj", time)[:, None, None]
    h = wrapped(w, f"{name}.conv2", group_norm(w, f"{name}.norm2", h, eps, silu=True), wrap)
    return h + (convolved(w, f"{name}.conv_shortcut", x) if f"{name}.conv_shortcut.weight" in w else x)


def transformer(w: dict, name: str, x: mx.array, given: mx.array) -> mx.array:
    h = convolved(w, f"{name}.proj_in", group_norm(w, f"{name}.norm", x, 1e-6)).flatten(1, 2)
    block = f"{name}.transformer_blocks.0"
    names = tuple(f"{block}.attn1.{part}" for part in ("to_q", "to_k", "to_v", "to_out.0"))
    normed = layer_norm(w, f"{block}.norm1", h, 1e-5)
    h = h + attention(w, names, normed, normed, 8)
    # The prompt is one token, so the attention of any texel to it is that token's value.
    h = h + linear(w, f"{block}.attn2.to_out.0", linear(w, f"{block}.attn2.to_v", given))
    a, b = mx.split(linear(w, f"{block}.ff.net.0.proj", layer_norm(w, f"{block}.norm3", h, 1e-5)), 2, axis=-1)
    h = h + linear(w, f"{block}.ff.net.2", a * nn.gelu(b))
    return x + convolved(w, f"{name}.proj_out", h.reshape(x.shape))


def denoised(w: dict, latents: mx.array, timestep: float, given: mx.array, wrap: mx.array) -> mx.array:
    """(1, H, W, 18) latents and the prompt's (1, 1, 768) embedding -> the noise in the latents"""
    kind = w["conv_in.weight"].dtype
    given = given.astype(kind)
    at = mx.array([timestep])[:, None] * mx.exp(-math.log(10000) * mx.arange(WAVES // 2) / (WAVES // 2))
    time = mx.concatenate([mx.cos(at), mx.sin(at)], axis=-1).astype(kind)
    at = (GUIDANCE - 1) * 1000 * mx.exp(-math.log(10000) * mx.arange(128) / 127)[None]
    scale = mx.concatenate([mx.sin(at), mx.cos(at)], axis=-1).astype(kind)
    time = time + linear(w, "time_embedding.cond_proj", scale)
    time = nn.silu(linear(w, "time_embedding.linear_2", nn.silu(linear(w, "time_embedding.linear_1", time))))

    x = wrapped(w, "conv_in", latents.astype(kind), wrap)
    skips = [x]
    for level in range(4):
        for i in range(2):
            x = resnet(w, f"down_blocks.{level}.resnets.{i}", x, wrap, 1e-5, time)
            if level < 3:
                x = transformer(w, f"down_blocks.{level}.attentions.{i}", x, given)
            skips.append(x)
        if level < 3:
            x = wrapped(w, f"down_blocks.{level}.downsamplers.0.conv", x, wrap, stride=2)
            skips.append(x)
    x = resnet(w, "mid_block.resnets.0", x, wrap, 1e-5, time)
    x = resnet(w, "mid_block.resnets.1", transformer(w, "mid_block.attentions.0", x, given), wrap, 1e-5, time)
    for level in range(4):
        for i in range(3):
            x = resnet(w, f"up_blocks.{level}.resnets.{i}", mx.concatenate([x, skips.pop()], axis=-1), wrap, 1e-5, time)
            if level:
                x = transformer(w, f"up_blocks.{level}.attentions.{i}", x, given)
        if level < 3:
            x = wrapped(w, f"up_blocks.{level}.upsamplers.0.conv", x, wrap, scale=2)
    return wrapped(w, "conv_out", group_norm(w, "conv_norm_out", x, 1e-5, silu=True), wrap)


def decoded(w: dict, latents: mx.array, wrap: mx.array) -> mx.array:
    """(1, H, W, 18) latents -> (1, 8H, 8W, 9)"""
    x = convolved(w, "post_quant_conv", latents.astype(w["post_quant_conv.weight"].dtype))
    x = resnet(w, "decoder.mid_block.resnets.0", wrapped(w, "decoder.conv_in", x, wrap), wrap, 1e-6)
    block = "decoder.mid_block.attentions.0"
    h = group_norm(w, f"{block}.group_norm", x, 1e-6).flatten(1, 2)
    names = tuple(f"{block}.{part}" for part in ("to_q", "to_k", "to_v", "to_out.0"))
    x = x + attention(w, names, h, h, 1).reshape(x.shape)
    x = resnet(w, "decoder.mid_block.resnets.1", x, wrap, 1e-6)
    for level in range(4):
        for i in range(3):
            x = resnet(w, f"decoder.up_blocks.{level}.resnets.{i}", x, wrap, 1e-6)
        if level < 3:
            x = wrapped(w, f"decoder.up_blocks.{level}.upsamplers.0.conv", x, wrap, scale=2)
    return wrapped(w, "decoder.conv_out", group_norm(w, "decoder.conv_norm_out", x, 1e-6, silu=True), wrap)
