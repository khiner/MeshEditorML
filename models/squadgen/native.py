"""SQuadGen's surface encoder, flow model and decoder in MLX, mirroring the model's PyTorch code."""

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from standalone.layers import attended, layer_norm, timestep
from standalone.layers import linear as dense

HERE = Path(__file__).parent
# Flow model blocks and heads, autoencoder layers
BLOCKS, HEADS = 28, 16
LAYERS = 24
FIELDS = ("cdf", "dcdf", "offset", "offsetc")


def load() -> dict:
    folder = HERE / "weights" / "ckpts"
    w = dict(mx.load(str(folder / "sqvae_geomae.safetensors"))) | dict(mx.load(str(folder / "sqdiffuse.safetensors")))
    mx.eval(w)
    return w


def product(x: mx.array, weight: mx.array, groups: int = 1) -> mx.array:
    """x (..., C) times weight (O, C / groups), as a grouped 1x1 convolution, which is exact on the GPU.

    A 32-bit matrix product there is about as exact as a 16-bit one, and the autoencoders' values reach the hundreds.
    """
    out = mx.conv2d(x.reshape(1, 1, -1, x.shape[-1]), weight[:, None, None, :], groups=groups)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def linear(w: dict, name: str, x: mx.array) -> mx.array:
    x = product(x, w[f"{name}.weight"])
    return x + w[f"{name}.bias"] if f"{name}.bias" in w else x


def norm(w: dict, name: str, x: mx.array) -> mx.array:
    return layer_norm(w, name, x, 1e-5)


def placed(w: dict, name: str, points: mx.array) -> mx.array:
    waves = linear(w, f"{name}.mlp_pos", points) * (2 * math.pi)
    return linear(w, f"{name}.mlp_pos_post", mx.concatenate([points, mx.sin(waves), mx.cos(waves)], axis=-1))


def embedded(w: dict, name: str, points: mx.array, normals: mx.array) -> mx.array:
    both = mx.concatenate([placed(w, name, points), linear(w, f"{name}.mlp_normal.0", normals)], axis=-1)
    return linear(w, f"{name}.mlp", both)


def attention(w: dict, name: str, x: mx.array, context: mx.array, heads: int) -> mx.array:
    """x (1, N, C), context (1, M, C). Each head is a group of `product`: keys and values are its kernels."""
    q, kv = linear(w, f"{name}.to_q", x), linear(w, f"{name}.to_kv", context)
    n, m, width = q.shape[1], kv.shape[1], q.shape[-1] // heads
    k, v = mx.split(kv[0], 2, axis=-1)
    keys = k.reshape(m, heads, width).transpose(1, 0, 2).reshape(heads * m, width)
    scores = product(q[0] * (1 / math.sqrt(width)), keys, heads).reshape(n, heads, m)
    values = v.reshape(m, heads, width).transpose(1, 2, 0).reshape(heads * width, m)
    attended = product(mx.softmax(scores, axis=-1).reshape(n, heads * m), values, heads)
    return linear(w, f"{name}.to_out", attended.reshape(1, n, heads * width))


def forward(w: dict, name: str, x: mx.array) -> mx.array:
    values, gates = mx.split(linear(w, f"{name}.fn.net.0", norm(w, f"{name}.norm", x)), 2, axis=-1)
    return linear(w, f"{name}.fn.net.2", values * nn.gelu(gates))


def layers(w: dict, name: str, x: mx.array) -> mx.array:
    for i in range(LAYERS):
        read = norm(w, f"{name}.layers.{i}.0.norm", x)
        x = x + attention(w, f"{name}.layers.{i}.0.fn", read, read, 8)
        x = x + forward(w, f"{name}.layers.{i}.1", x)
    return x


def code(w: dict, points: mx.array, normals: mx.array, many_points: mx.array, many_normals: mx.array) -> mx.array:
    """Points (1, N, 3), four times as many samples -> (1, N, 512)"""
    p = "cond_vae"
    x = embedded(w, f"{p}.point_embed", points, normals)
    around = norm(
        w, f"{p}.cross_attend_blocks.0.norm_context", embedded(w, f"{p}.point_embed", many_points, many_normals)
    )
    x = x + attention(w, f"{p}.cross_attend_blocks.0.fn", norm(w, f"{p}.cross_attend_blocks.0.norm", x), around, 1)
    x = x + forward(w, f"{p}.cross_attend_blocks.1", x)
    x = layers(w, p, linear(w, f"{p}.proj", linear(w, f"{p}.mean_fc", x)))
    return norm(w, f"{p}.decoder_cross_attn.norm_context", x)


def surface(w: dict, points: mx.array, normals: mx.array, many_points: mx.array, many_normals: mx.array) -> mx.array:
    """The flow model's per-block conditioning, constant across steps: (BLOCKS, N, 1152)"""
    read = code(w, points, normals, many_points, many_normals)
    added = [
        linear(w, f"pe_embed_list.{i}", read) + embedded(w, f"pe_embed_list2.{i}", points, normals)
        for i in range(BLOCKS)
    ]
    return mx.concatenate(added, axis=0)


def shifted(x: mx.array, shift: mx.array, scale: mx.array) -> mx.array:
    return mx.fast.layer_norm(x, None, None, 1e-6) * (1 + scale) + shift


def velocity(w: dict, x: mx.array, time: mx.array, added: mx.array) -> mx.array:
    """x (1, N, 32), time (1,), added from `surface`"""
    clock = timestep(w, time)[:, None]
    h = dense(w, "input_proj", x)
    for i in range(BLOCKS):
        b = f"blocks.{i}"
        h = h + added[i : i + 1]
        shift, scale, gate, shift2, scale2, gate2 = mx.split(dense(w, f"{b}.adaLN_modulation.1", clock), 6, axis=-1)
        qkv = dense(w, f"{b}.attn.qkv", shifted(h, shift, scale))
        q, k, v = qkv.reshape(1, -1, 3, HEADS, h.shape[-1] // HEADS).transpose(2, 0, 3, 1, 4)
        q, k = (mx.fast.rms_norm(t, w[f"{b}.attn.{n}_norm.weight"], 1.1920929e-07) for t, n in ((q, "q"), (k, "k")))
        # 16-bit attention is faster.
        y = attended(*(t.astype(mx.float16) for t in (q, k, v))).astype(x.dtype)
        h = h + gate * dense(w, f"{b}.attn.proj", y)
        y = nn.gelu_approx(dense(w, f"{b}.mlp.fc1", shifted(h, shift2, scale2)))
        h = h + gate2 * dense(w, f"{b}.mlp.fc2", y)
    shift, scale = mx.split(dense(w, "final_layer.adaLN_modulation.1", clock), 2, axis=-1)
    return dense(w, "final_layer.linear", shifted(h, shift, scale))


def trunk(w: dict, latent: mx.array) -> mx.array:
    """(1, N, 32) -> (1, N, 512)"""
    return layers(w, "latent_vae", linear(w, "latent_vae.proj", latent))


def fields(w: dict, read: mx.array, queries: mx.array) -> mx.array:
    """read from `trunk`, queries (1, Q, 3) -> (Q, 8), in FIELDS order"""
    p = "latent_vae"
    asked = norm(w, f"{p}.decoder_cross_attn.norm", placed(w, f"{p}.point_embed", queries))
    found = attention(w, f"{p}.decoder_cross_attn.fn", asked, read, 1)
    out = []
    for name in FIELDS:
        h = found
        for layer in (0, 2):
            h = nn.relu(linear(w, f"{p}.to_outputs.{name}.{layer}", h))
        h = linear(w, f"{p}.to_outputs.{name}.4", h)
        out.append(h / 7 if name == "offset" else h)
    return mx.concatenate(out, axis=-1)[0]
