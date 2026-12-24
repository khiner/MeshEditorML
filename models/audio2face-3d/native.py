"""The network of Audio2Face-3D 3.0 over the weights of its ONNX file, and the numbers for solving its motion for blend
shape weights.

Most of the weights are matrices to and from the coordinates of 29,604 vertices, between which the network only adds
and scales. `folded` multiplies them together ahead of time, so the network here stops at the layer before the
vertices. `solver` does the same for the vertices' products with the shapes, which is all the solve reads of them.
"""

import json
import math
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import onnx
from onnx import numpy_helper
from standalone.exported import constant
from standalone.layers import attended, layer_norm, linear

# Samples in a window, at 16 kHz, and from one window to the next
WINDOW, STRIDE = 16000, 8000
# Keys in a window's output, which are the middle ones of a whole window's
KEYS, ALL_KEYS, KEY_RATE = 30, 60, 60
IDENTITIES = ("Claire", "James", "Mark")
EMOTIONS = 10
# The values of a key: coordinates of the skin, the tongue and five points of the lower teeth, and two angles per eye
SIZES = {"skin": 24002 * 3, "tongue": 5602 * 3, "gum": 5 * 3, "eye": 4}
SCALES = {"skin": 20, "tongue": 3, "gum": 10, "eye": 10}
HEADS = {"skin": "final_layer", "tongue": "final_layer_tongue", "gum": "final_layer_gum", "eye": "final_layer_eye"}
EMBEDDINGS = {"skin": "face_embedding", "tongue": "tongue_embedding", "gum": "gum_embedding", "eye": "eye_embedding"}
LAYERS, HIDDEN, HEAD_SIZE = 2, 256, 64
STRIDES = (5, 2, 2, 2, 2, 2, 2)
# The two denoising steps' times. The first step's result sums its estimate, its input and new noise by these factors.
TIMES = (999, 0)
ESTIMATE, INPUT, NOISE = 0.9999793576744359, 2.0346327099186467e-09, math.exp(-10.095030096534572 / 2)


def original(file: Path) -> dict[str, np.ndarray]:
    """The ONNX file's weights by their names in PyTorch. The file has a linear layer's matrix transposed."""
    weights = {}
    for tensor in onnx.load(file).graph.initializer:
        name, value = tensor.name.removesuffix("_output_0"), numpy_helper.to_array(tensor)
        name = re.sub(r"(\w+)/\1\.", r"\1.", name.removeprefix("/model/").removeprefix("model.")).replace("/", ".")
        if name.endswith(".Transpose"):
            name, value = name.replace(".Transpose", ".weight"), value.T
        weights[name] = value
    return weights


def noise() -> np.ndarray:
    """(1, 3, ALL_KEYS, values). The network's input, the same for every window, as in NVIDIA's runtime."""
    shape = 1, 3, ALL_KEYS, sum(SIZES.values())
    return np.random.RandomState(0).standard_normal(shape).astype(np.float32)


def split(values: np.ndarray) -> dict[str, np.ndarray]:
    ends = np.cumsum(list(SIZES.values()))[:-1]
    return dict(zip(SIZES, np.split(values, ends, axis=-1), strict=True))


def sound_weights(weights: dict[str, np.ndarray], dtype: mx.Dtype) -> dict[str, mx.array]:
    named = {
        name: value for name, value in weights.items() if re.match(r"(audio_model|proj_hubert)\..*(weight|bias)$", name)
    }
    first = "audio_model.feature_extractor.conv_layers.0"
    named[f"{first}.scale"], named[f"{first}.bias"] = (
        weights[f"{first}.layer_norm.Unsqueeze{suffix}"][:, 0] for suffix in ("", "_1")
    )
    named["audio_model.encoder.pos_conv_embed.conv.weight"] = weights[
        "audio_model.encoder.pos_conv_embed.conv.weight.0.Mul"
    ]
    # MLX's kernels are (out, side, in), and PyTorch's (out, in, side).
    return {
        name: constant(
            value.swapaxes(1, 2) if value.ndim == 3 else value, mx.float32 if name.startswith(first) else dtype
        )
        for name, value in named.items()
    }


def between() -> np.ndarray:
    """(KEYS, 49): linear interpolation from HuBERT's frames to a window's middle keys."""
    frames = 49
    at = np.arange(ALL_KEYS)[(ALL_KEYS - KEYS) // 2 :][:KEYS] * (frames - 1) / (ALL_KEYS - 1)
    return np.maximum(1 - np.abs(at[:, None] - np.arange(frames)), 0).astype(np.float32)


def sound(w: dict[str, mx.array], windows: mx.array) -> mx.array:
    """(B, WINDOW) samples -> (B, KEYS, HIDDEN)"""
    x = windows[..., None]
    for i, stride in enumerate(STRIDES):
        name = f"audio_model.feature_extractor.conv_layers.{i}"
        x = mx.conv1d(x, w[f"{name}.conv.weight"], stride)
        if i == 0:
            x = (x - x.mean(axis=1, keepdims=True)) / mx.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
            x = x * w[f"{name}.scale"] + w[f"{name}.bias"]
        x = nn.gelu(x)
        if i == 0:
            x = x.astype(w["proj_hubert.weight"].dtype)
    x = linear(
        w,
        "audio_model.feature_projection.projection",
        layer_norm(w, "audio_model.feature_projection.layer_norm", x, 1e-5),
    )
    name = "audio_model.encoder"
    near = (
        mx.conv1d(x, w[f"{name}.pos_conv_embed.conv.weight"], padding=64, groups=16)
        + w[f"{name}.pos_conv_embed.conv.bias"]
    )
    x = layer_norm(w, f"{name}.layer_norm", x + nn.gelu(near[:, :-1]), 1e-5)
    for i in range(12):
        name = f"audio_model.encoder.layers.{i}"
        q, k, v = (
            mx.unflatten(linear(w, f"{name}.attention.{part}_proj", x), -1, (-1, HEAD_SIZE)).transpose(0, 2, 1, 3)
            for part in "qkv"
        )
        x = layer_norm(w, f"{name}.layer_norm", x + linear(w, f"{name}.attention.out_proj", attended(q, k, v)), 1e-5)
        wide = nn.gelu(linear(w, f"{name}.feed_forward.intermediate_dense", x))
        x = layer_norm(w, f"{name}.final_layer_norm", x + linear(w, f"{name}.feed_forward.output_dense", wide), 1e-5)
    return linear(w, "proj_hubert", mx.array(between(), x.dtype) @ x).astype(mx.float32)


def embedded(w: dict[str, mx.array], values: dict[str, mx.array]) -> mx.array:
    """From each part's values after its first matrix -> (KEYS, 285)"""
    parts = []
    for part, name in EMBEDDINGS.items():
        x, name = values[part], f"geometry_embedding.{name}"
        if part in ("skin", "tongue"):
            # A convolution over a key's features
            x = mx.conv1d(x[..., None], w[f"{name}.1.weight"], padding=4)[..., 0] + w[f"{name}.1.bias"]
        else:
            x = linear(w, f"{name}.2", nn.relu(x))
        parts.append(nn.relu(x))
    x = nn.relu(linear(w, "geometry_embedding.final.0", mx.concatenate(parts, axis=-1)))
    return linear(w, "geometry_embedding.final.2", x)


def folded(weights: dict[str, np.ndarray]) -> dict[str, mx.array]:
    small = r"(embed_id|emo_vector|geometry_embedding\.(final|\w+\.[12])|final_layer\w*\.0)\.(\d\.)?(weight|bias)$"
    w = {name: value for name, value in weights.items() if re.match(small, name)}
    middle = noise()[0, :, (ALL_KEYS - KEYS) // 2 :][:, :KEYS].astype(np.float64)
    means = split(weights[".Constant_2"])
    start = {}
    draws = [split(draw) for draw in middle]
    for part, size in SIZES.items():
        embedding, head = f"geometry_embedding.{EMBEDDINGS[part]}.0", f"{HEADS[part]}.2"
        into, onto = weights[f"{embedding}.weight"].astype(np.float64), weights[f"{head}.weight"].astype(np.float64)
        assert onto.shape[0] == into.shape[1] == size
        start[part] = draws[2][part] @ into.T + weights[f"{embedding}.bias"]
        w[f"{part}.weight"] = ESTIMATE * into @ onto
        w[f"{part}.identity"] = (
            ESTIMATE * (means[part] + weights[f"{head}.bias"]) @ into.T + weights[f"{embedding}.bias"]
        )
        w[f"{part}.noise"] = (INPUT * draws[2][part] + NOISE * draws[1][part]) @ into.T
        if part in ("gum", "eye"):
            w[f"{part}.values.weight"], w[f"{part}.values.bias"] = (
                SCALES[part] * onto,
                SCALES[part] * weights[f"{head}.bias"],
            )
    for layer in range(LAYERS):
        given, kept, bias = (
            weights[f"gru.Unsqueeze{f'_{i}' if i else ''}"][0] for i in range(3 * layer, 3 * layer + 3)
        )
        update_reset, change = np.split(bias.reshape(2, -1), [2 * HIDDEN], axis=1)
        w[f"gru.{layer}.given.weight"], w[f"gru.{layer}.given.bias"] = (
            given,
            np.concatenate([update_reset.sum(axis=0), change[0]]),
        )
        w[f"gru.{layer}.kept.weight"], w[f"gru.{layer}.kept.bias"] = (
            kept,
            np.concatenate([0 * update_reset[1], change[1]]),
        )
    times = weights["proj_time.0.weight"][:, list(TIMES)].T + weights["proj_time.0.bias"]
    w["times"] = times * np.tanh(np.logaddexp(0, times))
    w = {name: constant(value.astype(np.float32)) for name, value in w.items()}
    for name in ("face_embedding", "tongue_embedding"):
        w[f"geometry_embedding.{name}.1.weight"] = constant(w[f"geometry_embedding.{name}.1.weight"].transpose(0, 2, 1))
    with mx.stream(mx.cpu):
        w["start"] = constant(embedded(w, {part: mx.array(value.astype(np.float32)) for part, value in start.items()}))
    return w


def recurrent(w: dict[str, mx.array], name: str, x: mx.array, hidden: mx.array) -> mx.array:
    """A gated recurrent layer: (KEYS, C), (1, HIDDEN) -> (KEYS, HIDDEN)"""
    given, steps = linear(w, f"{name}.given", x), []
    for key in range(x.shape[0]):
        update, reset, change = mx.split(given[key : key + 1], 3, axis=-1)
        kept_update, kept_reset, kept_change = mx.split(linear(w, f"{name}.kept", hidden), 3, axis=-1)
        update = mx.sigmoid(update + kept_update)
        change = mx.tanh(change + mx.sigmoid(reset + kept_reset) * kept_change)
        hidden = (1 - update) * change + update * hidden
        steps.append(hidden)
    return mx.concatenate(steps)


def motion(
    w: dict[str, mx.array], heard: mx.array, identity: mx.array, emotion: mx.array, state: mx.array
) -> list[mx.array]:
    """(KEYS, HIDDEN), (1, 3) with a one, (KEYS, EMOTIONS), (2, LAYERS, HIDDEN) ->
    (KEYS, 512) for the skin, (KEYS, 512) for the tongue, (KEYS, 15) teeth, (KEYS, 4) eyes, the next window's state"""
    who, felt = mx.repeat(identity @ w["embed_id.weight"].T, KEYS, axis=0), emotion @ w["emo_vector.weight"].T
    geometry, states = w["start"], []
    for step in range(len(TIMES)):
        x = mx.concatenate([heard, geometry, who, mx.broadcast_to(w["times"][step], heard.shape), felt], axis=-1)
        for layer in range(LAYERS):
            x = recurrent(w, f"gru.{layer}", x, state[step, layer][None])
            states.append(x[-1])
        parts = {part: nn.relu(linear(w, f"{head}.0", x)) for part, head in HEADS.items()}
        if step == 0:
            geometry = embedded(
                w,
                {
                    part: value @ w[f"{part}.weight"].T + identity @ w[f"{part}.identity"] + w[f"{part}.noise"]
                    for part, value in parts.items()
                },
            )
    angles = [linear(w, f"{part}.values", parts[part]) for part in ("gum", "eye")]
    return [parts["skin"], parts["tongue"], *angles, mx.stack(states).reshape(state.shape)]


def lower_face(neutral: np.ndarray, settings: dict) -> np.ndarray:
    """(vertices,): 1 in the lower face and 0 in the upper, by height"""
    height = neutral[:, 1]
    height = (height - height.min()) / np.ptp(height)
    return 1 / (1 + np.exp((height - settings["face_mask_level"]) / settings["face_mask_softness"]))


def solver(files: Path, weights: dict[str, np.ndarray], identity: str) -> np.ndarray:
    """The numbers of an identity's `.face` file, which `export.py` describes."""
    settings = json.loads((files / f"model_config_{identity}.json").read_text())["config"]
    data, numbers = np.load(files / f"model_data_{identity}.npz"), []
    for part in ("skin", "tongue"):
        shapes = np.load(files / f"bs_{part}_{identity}.npz")
        solve = json.loads((files / f"bs_{part}_config_{identity}.json").read_text())["blendshape_params"]
        neutral, base = (source.astype(np.float64) for source in (data[f"neutral_{part}"], shapes["neutral"]))
        if part == "skin":
            vertices, strength = shapes["frontalMask"], settings["skin_strength"]
            lips, eyelids = data["lip_open_pose_delta"], data["eye_close_pose_delta"]
            moved = settings["lip_open_offset"] * lips - settings["eyelid_open_offset"] * eyelids
            lower = lower_face(neutral, settings)
            regions = [settings["lower_face_strength"] * lower, settings["upper_face_strength"] * (1 - lower)]
            smoothing = [settings["lower_face_smoothing"], settings["upper_face_smoothing"]]
        else:
            vertices, strength = np.arange(len(neutral)), settings["tongue_strength"]
            moved = np.tile([0, settings["tongue_height_offset"], settings["tongue_depth_offset"]], (len(neutral), 1))
            regions, smoothing = [np.ones(len(neutral))], [0]

        active = np.flatnonzero(solve["bsSolveActivePoses"])
        shape = np.stack([shapes[shapes["poseNames"][1 + i].decode()][vertices] for i in active]).astype(np.float64)
        count, flat = len(active), shape.reshape(len(active), -1)
        # The terms of NVIDIA's solver, which scale with the head's size
        scale = (np.linalg.norm(np.ptp(base, axis=0)) / solve["templateBBSize"]) ** 2
        kept = 100 * scale * solve["strengthTemporalSmoothing"]
        pairs = np.array(solve["bsSolveSymmetryPoses"])[active]
        apart = np.zeros((pairs.max() + 1, count))
        for pair, row in enumerate(apart):
            row[pairs == pair] = 1, -1
        square = flat @ flat.T + 0.25 * scale * solve["strengthL1regularization"] ** 2
        square += (10 * scale * solve["strengthL2regularization"] + kept) * np.eye(count)
        square += 10 * scale * solve["strengthSymmetry"] * apart.T @ apart

        head = f"{HEADS[part]}.2"
        onto = np.concatenate([weights[f"{head}.weight"], weights[f"{head}.bias"][:, None]], axis=1).astype(np.float64)
        onto = np.concatenate([strength * SCALES[part] * onto, moved.reshape(-1, 1)], axis=1)
        onto = onto.reshape(len(neutral), -1)
        products = np.stack(
            [
                (shape * region[vertices, None]).reshape(count, -1) @ onto[vertices].reshape(flat.shape[1], -1)
                for region in regions
            ]
        )
        products[0, :, -1] += flat @ (neutral - base)[vertices].ravel()
        rates = [1 - 0.5 ** (1 / KEY_RATE / seconds) if seconds else 1 for seconds in smoothing]
        multipliers, offsets = (np.array(solve[f"bsWeight{kind}"])[active] for kind in ("Multipliers", "Offsets"))
        numbers += [rates, [kept], multipliers, offsets, square, products]
    return np.concatenate([np.ravel(part) for part in numbers]).astype(np.float32)
