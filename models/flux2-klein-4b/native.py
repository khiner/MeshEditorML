"""FLUX.2 klein's transformer pass and autoencoder over mflux's modules, which hold the weights.

The values are mflux's up to rounding, in fewer passes over memory: an attention's norm and rotary turn each read and
write 16-bit values once, and a group norm reads its 16-bit map twice, where mflux makes 32-bit copies.
"""

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_map
from standalone.layers import attended

# The autoencoder holds a (1, H, W, C) map as strips of ROWS rows, an even number. No buffer is then a whole map, or the
# larger ones MLX's 3x3 convolution works in, and MLX reuses the few sizes of buffer there are.
ROWS = 64
# Queries of one pass of the autoencoder's attention, whose scores are queries by 16,384 keys
QUERIES = 4096


def turn(net, ids: mx.array) -> tuple[mx.array, mx.array]:
    """(N, 4) positions -> the rotary factors of a head's pairs of values and of the pairs swapped, (1, 1, N, 64, 2)."""
    cos, sin = net.pos_embed(ids)
    return mx.stack([cos, cos], axis=-1)[None, None], mx.stack([-sin, sin], axis=-1)[None, None]


def turned(x: mx.array, turn: tuple[mx.array, mx.array]) -> mx.array:
    same, swapped = turn
    pairs = x.astype(mx.float32).reshape(*x.shape[:-1], -1, 2)
    return (pairs * same + pairs[..., ::-1] * swapped).astype(mx.bfloat16).reshape(x.shape)


def heads(x: mx.array, count: int) -> mx.array:
    return x.reshape(1, x.shape[1], count, -1).transpose(0, 2, 1, 3)


def modulated(norm, x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    return (1 + scale) * norm(x) + shift


def double(block, image, text, image_modulation, text_modulation, turn):
    (shift, scale, gate), (shift_2, scale_2, gate_2) = image_modulation
    (text_shift, text_scale, text_gate), (text_shift_2, text_scale_2, text_gate_2) = text_modulation
    attn = block.attn
    h, t = modulated(block.norm1, image, shift, scale), modulated(block.norm1_context, text, text_shift, text_scale)
    n = attn.heads
    q = mx.concatenate([attn.norm_added_q(heads(attn.add_q_proj(t), n)), attn.norm_q(heads(attn.to_q(h), n))], axis=2)
    k = mx.concatenate([attn.norm_added_k(heads(attn.add_k_proj(t), n)), attn.norm_k(heads(attn.to_k(h), n))], axis=2)
    v = mx.concatenate([heads(attn.add_v_proj(t), n), heads(attn.to_v(h), n)], axis=2)
    out = attended(turned(q, turn), turned(k, turn), v)
    count = text.shape[1]
    text = text + text_gate * attn.to_add_out(out[:, :count])
    image = image + gate * attn.to_out(out[:, count:])
    image = image + gate_2 * block.ff(modulated(block.norm2, image, shift_2, scale_2))
    text = text + text_gate_2 * block.ff_context(modulated(block.norm2_context, text, text_shift_2, text_scale_2))
    return image, text


def single(block, hidden, modulation, turn):
    shift, scale, gate = modulation
    attn = block.attn
    width = attn.inner_dim
    projected = attn.to_qkv_mlp_proj(modulated(block.norm, hidden, shift, scale))
    q, k, v, a, b = mx.split(projected, [width, 2 * width, 3 * width, 3 * width + attn.mlp_hidden_dim], axis=-1)
    q, k, v = heads(q, attn.heads), heads(k, attn.heads), heads(v, attn.heads)
    out = attended(turned(attn.norm_q(q), turn), turned(attn.norm_k(k), turn), v)
    return hidden + gate * attn.to_out(mx.concatenate([out, nn.silu(a) * b], axis=-1))


def flow(net, image: mx.array, text: mx.array, timestep: mx.array, turn: tuple[mx.array, mx.array]) -> mx.array:
    """Embedded tokens, (1, N, 3072) of the image and (1, T, 3072) of the text -> the image tokens' (1, N, 128)."""
    embedded = net.time_guidance_embed(mx.full((1,), timestep, dtype=image.dtype), None).astype(mx.bfloat16)
    image_modulation = net.double_stream_modulation_img(embedded)
    text_modulation = net.double_stream_modulation_txt(embedded)
    for block in net.transformer_blocks:
        image, text = double(block, image, text, image_modulation, text_modulation, turn)
    hidden = mx.concatenate([text, image], axis=1)
    modulation = net.single_stream_modulation(embedded)[0]
    for block in net.single_transformer_blocks:
        hidden = single(block, hidden, modulation, turn)
    return net.proj_out(net.norm_out(hidden[:, text.shape[1] :], embedded))


def in_float16(vae) -> None:
    """Cast the autoencoder's weights. Its maps reach the hundreds, where float16 holds three more bits than
    bfloat16: a decoded image is 67 dB from the 32-bit autoencoder's, against 58 dB."""
    vae.update(tree_map(lambda w: w.astype(mx.float16) if w.dtype == mx.bfloat16 else w, vae.parameters()))
    mx.eval(vae.parameters())


# One thread per row and group: 32-bit sums of a 16-bit (1, R, W, C) strip and of its squares.
group_sums = mx.fast.metal_kernel(
    name="group_sums",
    input_names=["x"],
    output_names=["sums"],
    source="""
        uint row = thread_position_in_grid.y, group = thread_position_in_grid.x;
        uint width = x_shape[2], channels = x_shape[3], each = channels / GROUPS;
        size_t first = size_t(row) * width * channels + group * each;
        float sum = 0, squares = 0;
        for (uint w = 0; w < width; ++w) {
            for (uint c = 0; c < each; ++c) {
                float value = x[first + size_t(w) * channels + c];
                sum += value;
                squares += value * value;
            }
        }
        sums[(row * GROUPS + group) * 2] = sum;
        sums[(row * GROUPS + group) * 2 + 1] = squares;
    """,
)

Strips = list[mx.array]


def strips_of(x: mx.array) -> Strips:
    return [x[:, top : top + ROWS] for top in range(0, x.shape[1], ROWS)]


def height_of(strips: Strips) -> int:
    return sum(strip.shape[1] for strip in strips)


def rows(strips: Strips, first: int, last: int) -> mx.array:
    """Rows [first, last) of the map, those past its ends being zeros."""
    zeros = mx.zeros((1, 1, *strips[0].shape[2:]), strips[0].dtype)
    pieces = [zeros] * -min(first, 0)
    for i, strip in enumerate(strips):
        top = i * ROWS
        a, b = max(first, top), min(last, top + strip.shape[1])
        if a < b:
            pieces.append(strip[:, a - top : b - top])
    pieces += [zeros] * max(last - height_of(strips), 0)
    return mx.concatenate(pieces, axis=1)


def normed(norm, strips: Strips, activate: bool = True) -> Strips:
    """Group norm, then SiLU."""
    groups = norm.num_groups
    each = strips[0].shape[-1] // groups
    sums = 0
    for strip in strips:
        sums += group_sums(
            inputs=[strip],
            template=[("GROUPS", groups)],
            grid=(groups, strip.shape[1], 1),
            threadgroup=(groups, 1, 1),
            output_shapes=[(strip.shape[1], groups, 2)],
            output_dtypes=[mx.float32],
        )[0].sum(axis=0)
    mean, square = mx.split(sums / (height_of(strips) * strips[0].shape[2] * each), 2, axis=-1)
    scale = mx.rsqrt(square - mean * mean + norm.eps) * norm.weight.astype(mx.float32).reshape(groups, each)
    bias = norm.bias.astype(mx.float32).reshape(groups, each)

    def one(x: mx.array) -> mx.array:
        y = (x.astype(mx.float32).reshape(*x.shape[:3], groups, each) - mean) * scale + bias
        if activate:
            y = y * mx.sigmoid(y)
        return y.astype(x.dtype).reshape(x.shape)

    return [one(strip) for strip in strips]


def conv(layer, strips: Strips, doubled: bool = False) -> Strips:
    """A 3x3 convolution with padding 1. `doubled`: of the map with each texel repeated 2x2."""
    height = height_of(strips) * (2 if doubled else 1)
    out = []
    for top in range(0, height, ROWS):
        bottom = min(top + ROWS, height)
        if doubled:
            x = rows(strips, top // 2 - 1, bottom // 2 + 1)
            x = mx.repeat(mx.repeat(x, 2, axis=1), 2, axis=2)[:, 1:-1]
        else:
            x = rows(strips, top - 1, bottom + 1)
        out.append(mx.conv2d(x, layer.weight, padding=(0, 1)) + layer.bias)
    return out


def halved(layer, strips: Strips) -> Strips:
    """A 3x3 convolution of stride 2, of the map with a row and a column of zeros past its ends."""
    height = height_of(strips) // 2
    out = []
    for top in range(0, height, ROWS):
        x = rows(strips, 2 * top, 2 * min(top + ROWS, height) + 1)
        out.append(layer(mx.pad(x, ((0, 0), (0, 0), (0, 1), (0, 0)))))
    return out


def resnet(block, strips: Strips) -> Strips:
    h = conv(block.conv1, normed(block.norm1, strips))
    h = conv(block.conv2, normed(block.norm2, h))
    if block.conv_shortcut is not None:
        strips = [block.conv_shortcut(strip) for strip in strips]
    return [a + b for a, b in zip(h, strips, strict=True)]


def middle(block, strips: Strips) -> Strips:
    strips = resnet(block.resnets[0], strips)
    attention = block.attentions[0]
    x = mx.concatenate(strips, axis=1)
    _, height, width, channels = x.shape
    h = mx.concatenate(normed(attention.group_norm, strips, activate=False), axis=1)
    q, k, v = (f(h).reshape(1, 1, height * width, channels) for f in (attention.to_q, attention.to_k, attention.to_v))
    out = mx.concatenate([attended(q[:, :, i : i + QUERIES], k, v) for i in range(0, height * width, QUERIES)], axis=1)
    return resnet(block.resnets[1], strips_of(x + attention.to_out(out.reshape(x.shape))))


def decode(vae, latents: mx.array) -> mx.array:
    """(1, 32, H, W) latents -> (1, 8H, 8W, 3) in [-1, 1]."""
    net = vae.decoder
    strips = strips_of(vae.post_quant_conv(latents.transpose(0, 2, 3, 1).astype(mx.float16)))
    strips = middle(net.mid_block, conv(net.conv_in, strips))
    for block in net.up_blocks:
        for layer in block.resnets:
            strips = resnet(layer, strips)
        for layer in block.upsamplers:
            strips = conv(layer.conv, strips, doubled=True)
    return mx.concatenate(conv(net.conv_out, normed(net.conv_norm_out, strips)), axis=1)


def encode(vae, picture: mx.array) -> mx.array:
    """(1, 3, H, W) in [-1, 1] -> (1, 32, H / 8, W / 8) latents."""
    net = vae.encoder
    strips = conv(net.conv_in, strips_of(picture.transpose(0, 2, 3, 1).astype(mx.float16)))
    for block in net.down_blocks:
        for layer in block.resnets:
            strips = resnet(layer, strips)
        for layer in block.downsamplers:
            strips = halved(layer.conv, strips)
    strips = conv(net.conv_out, normed(net.conv_norm_out, middle(net.mid_block, strips)))
    return vae.quant_conv(mx.concatenate(strips, axis=1))[..., : vae.latent_channels].transpose(0, 3, 1, 2)
