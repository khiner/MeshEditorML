"""TRELLIS.2's networks as shapeless MLX functions over the checkpoints' weights.

A shapeless function can contain no slice, split or sized reshape, so every weight is cut before tracing.
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from standalone.exported import constant
from standalone.layers import attended, linear, timestep

HEADS, HEAD = 12, 128
CHANNELS = HEADS * HEAD
BLOCKS = 30
F16, BF16, F32 = mx.float16, mx.bfloat16, mx.float32
# The decoders' ConvNeXt blocks at each level. The shape encoder mirrors them.
DECODED, ENCODED = (4, 16, 8, 4, 0), (0, 4, 8, 16, 4)


def layer_norm(x, eps=1e-6, w=None, name=None):
    """At 32 bits, as in the port."""
    weight, bias = (w[f"{name}.weight"], w[f"{name}.bias"]) if name else (None, None)
    return mx.fast.layer_norm(x.astype(F32), weight, bias, eps).astype(x.dtype)


def flow(w):
    """One function, as `export.py` describes: its argument count selects the keys or a velocity. The weights it reads
    are added to `w`."""
    # The blocks' matrices run at the checkpoint's 16 bits, the rest at 32, as in the port.
    w |= {name: x.astype(F32) for name, x in w.items() if ".to_" not in name and ".mlp.mlp." not in name}

    def cut(name, source, rows):
        for kind in ("weight", "bias"):
            w[f"{name}.{kind}"] = constant(w[f"{source}.{kind}"][rows])

    for index in range(BLOCKS):
        b = f"blocks.{index}"
        for part, start in (("q", 0), ("k", CHANNELS)):
            # The even and the odd channels: the two halves that a position's rotation mixes
            for half in (0, 1):
                name = f"{b}.{part}.{half}"
                cut(name, f"{b}.self_attn.to_qkv", slice(start + half, start + CHANNELS, 2))
                w[f"{name}.gamma"] = constant(w[f"{b}.self_attn.{part}_rms_norm.gamma"][:, half::2])
        cut(f"{b}.v", f"{b}.self_attn.to_qkv", slice(2 * CHANNELS, None))
        cut(f"{b}.cross_k", f"{b}.cross_attn.to_kv", slice(CHANNELS))
        cut(f"{b}.cross_v", f"{b}.cross_attn.to_kv", slice(CHANNELS, None))
        for part, shift in enumerate(mx.split(w[f"{b}.modulation"], 6)):
            w[f"{b}.shift.{part}"] = constant(shift)
        # Every value of an all-zero condition is the values' bias, which attention then returns.
        w[f"{b}.empty"] = constant(linear(w, f"{b}.cross_attn.to_out", w[f"{b}.cross_v.bias"]))
    for part in range(6):
        cut(f"shared.{part}", "adaLN_modulation.1", slice(part * CHANNELS, (part + 1) * CHANNELS))
    # Position phases: each axis rotates a third of a head's channel pairs, at frequencies from 1 down to 1/10000.
    third = HEAD // 2 // 3
    falling = 1.0 / (10000.0 ** (np.arange(third, dtype=np.float32) / third))
    frequencies = constant(np.pad(np.kron(np.eye(3, dtype=np.float32), falling), ((0, 0), (0, HEAD // 2 - 3 * third))))

    def gelu(x):
        """`nn.gelu_approx` at 32 bits, written out: MLX's own is slower compiled."""
        wide = x.astype(F32)
        return (0.5 * wide * (1.0 + mx.tanh(math.sqrt(2.0 / math.pi) * (wide + 0.044715 * wide * wide * wide)))).astype(
            x.dtype
        )

    def split(name, x):
        x = linear(w, name, x)
        return mx.unflatten(x, -1, (HEADS, x.shape[-1] // HEADS))

    def heads(a):
        return mx.expand_dims(a, 0).transpose(0, 2, 1, 3)

    def unit(x, name):
        """The port's norm, `x / |x| * gamma * sqrt(HEAD)`, as an RMS norm at 32 bits."""
        return (mx.fast.rms_norm(x.astype(F32), None, 1e-12 / HEAD) * w[f"{name}_rms_norm.gamma"]).astype(x.dtype)

    def turned(h, name, cos, sin):
        """`unit` over a head's even and odd channels together, then the position's rotation."""
        a, b = (split(f"{name}.{half}", h).astype(F32) for half in (0, 1))
        length = mx.sqrt(mx.sum(a * a, axis=-1, keepdims=True) + mx.sum(b * b, axis=-1, keepdims=True) + 1e-12)
        a = (a / length * w[f"{name}.0.gamma"] * math.sqrt(HEAD)).astype(h.dtype)
        b = (b / length * w[f"{name}.1.gamma"] * math.sqrt(HEAD)).astype(h.dtype)
        return mx.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1).astype(h.dtype)

    def keys(cond):
        cond = mx.squeeze(cond, 0).astype(BF16)
        names = [f"blocks.{index}" for index in range(BLOCKS)]
        k = [heads(unit(split(f"{b}.cross_k", cond), f"{b}.cross_attn.k")) for b in names]
        return mx.concatenate(k), mx.concatenate([heads(split(f"{b}.cross_v", cond)) for b in names])

    def run(x, t, coords, keys=None, values=None):
        time = timestep(w, t)
        shared_shifts = [mx.squeeze(linear(w, f"shared.{part}", time), 0) for part in range(6)]
        phases = mx.expand_dims(coords.astype(F32) @ frequencies, 1)
        cos, sin = mx.cos(phases), mx.sin(phases)
        x = linear(w, "input_layer", x).astype(BF16)
        for index in range(BLOCKS):
            b = f"blocks.{index}"
            shift, scale, gate, shift_mlp, scale_mlp, gate_mlp = (
                (w[f"{b}.shift.{part}"] + shared).astype(BF16) for part, shared in enumerate(shared_shifts)
            )
            h = layer_norm(x) * (1 + scale) + shift
            q, k = (heads(turned(h, f"{b}.{part}", cos, sin)) for part in ("q", "k"))
            out = attended(q, k, heads(split(f"{b}.v", h)))
            x = x + linear(w, f"{b}.self_attn.to_out", mx.squeeze(out, 0)) * gate
            if keys is None:
                x = x + w[f"{b}.empty"]
            else:
                h = layer_norm(x, w=w, name=f"{b}.norm2")
                q = heads(unit(split(f"{b}.cross_attn.to_q", h), f"{b}.cross_attn.q"))
                out = attended(q, *(mx.take(held, mx.array([index]), 0) for held in (keys, values)))
                x = x + linear(w, f"{b}.cross_attn.to_out", mx.squeeze(out, 0))
            h = layer_norm(x) * (1 + scale_mlp) + shift_mlp
            x = x + linear(w, f"{b}.mlp.mlp.2", gelu(linear(w, f"{b}.mlp.mlp.0", h))) * gate_mlp
        return linear(w, "out_layer", layer_norm(x.astype(F32), 1e-5))

    return lambda *inputs: keys(*inputs) if len(inputs) == 1 else run(*inputs)


def gathered(x, rows):
    """The index one past the end reads zeros."""
    padded = mx.concatenate([x, mx.zeros((1, x.shape[-1]), dtype=x.dtype)], axis=0)
    return mx.flatten(mx.take(padded, rows, axis=0), -2)


def convolution(w, name, x, neighbors):
    """One matrix product of each voxel's 27 neighbors with the (out, 3, 3, 3, in) kernel."""
    kernel = w[f"{name}.weight"]
    outputs, inputs = kernel.shape[0], kernel.shape[-1]
    weight = kernel.reshape(outputs, 27, inputs).transpose(1, 2, 0).reshape(27 * inputs, outputs)
    return gathered(x, neighbors) @ weight + w[f"{name}.bias"]


def convnext(w, level, count, x, neighbors):
    for index in range(count):
        b = f"blocks.{level}.{index}"
        h = layer_norm(convolution(w, f"{b}.conv", x, neighbors), w=w, name=f"{b}.norm")
        x = linear(w, f"{b}.mlp.2", nn.silu(linear(w, f"{b}.mlp.0", h))) + x
    return x


def decoder_stages(w, mean, deviation):
    """`stage(level, *inputs)`, as `export.py` describes."""
    w |= {name: x.astype(F32) for name, x in w.items() if name.startswith(("from_latent", "output_layer"))}
    predicts = "blocks.0.4.to_subdiv.weight" in w

    def children_of(name, h, x, children, neighbors):
        """The kept children's features: each has an eighth of its voxel's in `h`, and in `x`, repeated to as many."""

        def kept(x):
            return mx.take(mx.flatten(mx.unflatten(x, -1, (8, x.shape[-1] // 8)), 0, 1), children, axis=0)

        h, skip = kept(h), kept(x)
        repeats = mx.ones((h.shape[-1] // skip.shape[-1],), dtype=x.dtype)
        skip = mx.flatten(mx.expand_dims(skip, -1) * repeats, -2)
        return convolution(w, f"{name}.conv2", nn.silu(layer_norm(h)), neighbors) + skip

    def stage(level, *inputs):
        *given, neighbors = inputs
        if level == 0:
            x = linear(w, "from_latent", given[0] * deviation + mean).astype(F16)
        else:
            x = children_of(f"blocks.{level - 1}.{DECODED[level - 1]}", *given, neighbors)
        x = convnext(w, level, DECODED[level], x, neighbors)
        if level == 4:
            out = linear(w, "output_layer", layer_norm(x.astype(F32), 1e-5))
            return out if predicts else out * 0.5 + 0.5
        b = f"blocks.{level}.{DECODED[level]}"
        h = convolution(w, f"{b}.conv1", nn.silu(layer_norm(x, w=w, name=f"{b}.norm1")), neighbors)
        return (linear(w, f"{b}.to_subdiv", x), h, x) if predicts else (h, x)

    return stage


def encoder_stages(w, mean, deviation):
    """`stage(level, *inputs)`, as `export.py` describes, from 512^3 voxels to the 32^3 latent."""
    # The latent is the first half of the last layer's outputs, the distribution's mean.
    w |= {name: constant(w[name][: mean.shape[0]], F32) for name in ("to_latent.weight", "to_latent.bias")}

    def stage(level, x, neighbors, children=None, above=None):
        if level == 0:
            x = linear(w, "input_layer", x - 0.5).astype(F16)
        x = convnext(w, level, ENCODED[level], x, neighbors)
        if level == 4:
            return (linear(w, "to_latent", layer_norm(x.astype(F32), 1e-5)) - mean) / deviation
        b = f"blocks.{level}.{ENCODED[level]}"
        h = nn.silu(layer_norm(x, w=w, name=f"{b}.norm1"))
        h = gathered(convolution(w, f"{b}.conv1", h, neighbors), children)
        h = convolution(w, f"{b}.conv2", nn.silu(layer_norm(h)), above)
        # The skip averages the children's features in runs of channels, down to the level above's count.
        runs = (h.shape[-1], 8 * x.shape[-1] // h.shape[-1])
        return h + mx.mean(mx.unflatten(gathered(x, children), -1, runs), axis=-1)

    return stage
