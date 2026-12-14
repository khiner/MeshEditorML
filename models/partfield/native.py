"""PartField's point encoder, tri-plane U-Net and transformer in MLX, mirroring the authors' code with channels last."""

import itertools

import mlx.core as mx
import mlx.nn as nn
from standalone import layers
from standalone.layers import attended, layer_norm, linear

POINTS = 100000
SIDE = 128
FEATURES = 448
# Channels of a point's feature
WIDTH = 256
VOXELS = 32
TOKENS = 32
HEADS = 8


def averaged(values, index, cells):
    counted = mx.concatenate([values, mx.ones((values.shape[0], 1))], axis=-1)
    # GPU scatter-add order varies between calls, which changes the sums' last bits.
    with mx.stream(mx.cpu):
        sums = mx.zeros((cells, counted.shape[-1])).at[index].add(counted)
    return sums[:, :-1] / mx.maximum(sums[:, -1:], 1.0)


def laid(points, features):
    """Points (100000, 3), their features (100000, 256) -> (384, 128, 256): the features averaged over each texel of
    the xy, yz and xz planes. The app computes this in its own code, between the two functions.
    """
    cell = mx.floor(mx.clip(points / 2 / (1 + 10e-6) + 0.5, 0, 1 - 10e-6) * SIDE).astype(mx.int32)
    planes = [
        averaged(features, cell[:, first] + SIDE * cell[:, second], SIDE * SIDE).reshape(SIDE, SIDE, -1)
        for first, second in ((0, 1), (1, 2), (0, 2))
    ]
    return mx.concatenate(planes, axis=0)


def load(weights: dict) -> dict[str, mx.array]:
    # A kernel of side 1 is a matrix.
    return {
        name: value.flatten(1) if value.ndim > 2 and value.shape[1:-1] in ((1,), (1, 1)) else value
        for name, value in layers.loaded(weights).items()
    }


def conv(w, name, x):
    return layers.conv(w, name, x[None])[0]


def instance_norm(x, eps):
    return nn.InstanceNorm(x.shape[-1], eps)(x[None])[0]


def group_norm(w, name, x):
    norm = nn.GroupNorm(min(x.shape[-1], 32), x.shape[-1], eps=1e-6, affine=False, pytorch_compatible=True)
    return norm(x[None])[0] * w[f"{name}.weight"] + w[f"{name}.bias"]


def point_features(w, points):
    """(100000, 3) in a cube of side 1.8 about the origin -> (100000, 256)"""
    name = "pvcnn.pc_encoder.encoder.0"
    # As in the authors' code: position, twice the position, two zeros of padding
    given = mx.concatenate([points, 2 * points, mx.zeros((points.shape[0], 2))], axis=-1)
    place = mx.clip((points + 1) / 2 * VOXELS, 0, VOXELS - 1)
    cell = mx.round(place).astype(mx.int32)
    index = (cell[:, 0] * VOXELS + cell[:, 1]) * VOXELS + cell[:, 2]
    grid = averaged(given, index, VOXELS**3).reshape(VOXELS, VOXELS, VOXELS, -1)
    for layer in (0, 3):
        grid = nn.leaky_relu(instance_norm(conv(w, f"{name}.voxel_layers.{layer}", grid), 1e-4), 0.1)
    # Trilinear. The authors' code reads the grid with its first and last axes swapped.
    flat = grid.reshape(VOXELS**3, -1)
    low = mx.floor(place)
    ends = [low.astype(mx.int32), mx.minimum(low.astype(mx.int32) + 1, VOXELS - 1)]
    shares = [1 - (place - low), place - low]
    near = 0
    for z, y, x in itertools.product((0, 1), repeat=3):
        at = (ends[z][:, 2] * VOXELS + ends[y][:, 1]) * VOXELS + ends[x][:, 0]
        share = shares[x][:, 0] * shares[y][:, 1] * shares[z][:, 2]
        near = near + mx.take(flat, at, axis=0) * share[:, None]
    return near + nn.relu(instance_norm(linear(w, f"{name}.point_features.layers.0", given), 1e-5))


def block(w, name, x):
    """x is the three planes concatenated along the first axis."""
    h = conv(w, f"{name}.conv1", nn.silu(group_norm(w, f"{name}.norm1", x)))
    h = nn.silu(group_norm(w, f"{name}.norm_mid", h))
    # Concatenate each plane with the other two's means along the axis it shares with each.
    parts = mx.split(h, 3)
    parts[2] = parts[2].transpose(1, 0, 2)
    mixed = []
    for plane, part in enumerate(parts):
        across = mx.mean(parts[(plane + 1) % 3], axis=1)[None, :, :]
        along = mx.mean(parts[(plane + 2) % 3], axis=0)[:, None, :]
        beside = [part, mx.broadcast_to(across, part.shape), mx.broadcast_to(along, part.shape)]
        mixed.append(linear(w, f"{name}.conv_3daware.plane_convs.{plane}", mx.concatenate(beside, axis=-1)))
    mixed[2] = mixed[2].transpose(1, 0, 2)
    h = conv(w, f"{name}.conv2", nn.silu(group_norm(w, f"{name}.norm2", mx.concatenate(mixed))))
    return h + (linear(w, f"{name}.nin_shortcut", x) if x.shape[-1] != h.shape[-1] else x)


def unet(w, x):
    name = "pvcnn.unet_encoder"
    kept = []
    for level in range(3):
        x = block(w, f"{name}.down_convs.{level}.block", x)
        kept.append(x)
        if level < 2:
            x = nn.AvgPool2d(2)(x[None])[0]
    for level in range(2):
        x = mx.concatenate([nn.Upsample(2)(x[None])[0], kept[1 - level]], axis=-1)
        x = block(w, f"{name}.up_convs.{level}.block", group_norm(w, f"{name}.up_convs.{level}.norm1", x))
    return linear(w, f"{name}.conv_final", nn.silu(group_norm(w, f"{name}.norm_out", x)))


def planes(w, laid):
    """`laid`'s averages -> (3, 128, 128, 448), each plane indexed by its second axis, then its first"""
    name = "triplane_transformer"
    given = unet(w, laid).reshape(3, SIDE, SIDE, -1)
    x = given
    for layer in (0, 3):
        x = nn.MaxPool2d(2)(nn.relu(layers.conv(w, f"{name}.downsampler.{layer}", x)))
    x = x.flatten(0, 2)[None] + w[f"{name}.pos_embed"]
    for layer in range(6):
        at = f"{name}.transformer.layers.{layer}"
        read = layer_norm(w, f"{at}.norm1", x)
        q, k, v = (
            mx.unflatten(read @ part.T, -1, (HEADS, -1)).transpose(0, 2, 1, 3)
            for part in mx.split(w[f"{at}.self_attn.in_proj_weight"], 3)
        )
        x = x + linear(w, f"{at}.self_attn.out_proj", attended(q, k, v))
        x = x + linear(w, f"{at}.mlp.3", nn.gelu(linear(w, f"{at}.mlp.0", layer_norm(w, f"{at}.norm2", x))))
    x = layer_norm(w, f"{name}.transformer.norm", x).reshape(3, TOKENS, TOKENS, -1)
    wide = linear(w, f"{name}.mlp.2", nn.relu(linear(w, f"{name}.mlp.0", given)))
    # `layers.upsampled` computes the same in more time.
    fine = mx.einsum("pyxc,ohwc->pyhxwo", x, w[f"{name}.upsampler.weight"]).reshape(wide.shape)
    # The first 64 channels are a distance field's, unused for parts.
    return (wide + fine + w[f"{name}.upsampler.bias"])[..., -FEATURES:]
