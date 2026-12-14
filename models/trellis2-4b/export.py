# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "mlx==0.32.5",
#     "numpy<2.4",
#     "pillow",
#     "safetensors",
# ]
# ///
"""Regenerate the functions of `artifacts/image2mesh.trellis/`, a `.mlx` folder each.

* `encoder`: (1, 512, 512, 3) image, normalized by ImageNet's mean and deviation -> (1, 1029, 1024) tokens.
* `structure`, `shape`, `texture`: flow models, each file's functions selected by their arguments. The encoder's
  tokens -> every block's cross-attention keys and values, (30, 12, 1029, 128) each. (N, C) tokens, time in
  [0, 1000], (N, 3) z, y, x, the keys and the values -> velocity; without keys and values, the velocity for an
  all-zero condition (not `texture`, which is not guided). C is 8, 32 and 64. `structure` takes only the 4096 cells
  of a 16^3 grid.
* `structure-decoder`: (4096, 8) -> (32, 32, 32) occupancy logits.
* `shape-decoder.L`, `texture-decoder.L`, L from 0 to 4: level 0 takes the latent and a neighbor table, the others
  the previous level's `h` and `x`, the kept rows of its eight-fold features and the kept voxels' neighbor table.
  Each returns `(h, x)`, after the logits of each voxel's eight children for the shape decoder. Level 4 returns the
  output, a texture's in [0, 1].
* `shape-encoder.L`: levels 0 to 3 take features, a neighbor table, the rows of the eight children of each voxel of
  the level above and that level's neighbor table, and return its features. Level 4 takes features and a neighbor
  table and returns the normalized latent. Level 0's features are (N, 6): a voxel's vertex within it in [0, 1], and
  whether the surface crosses each of its three edges.

All but `encoder`, `structure` and `structure-decoder` take any voxel count N. A neighbor table is (N, 27) rows in
kernel order. A missing neighbor or child is N. Child k of a voxel is at twice its coordinates plus
(k % 2, k // 2 % 2, k // 4).

The check compares each file with its function on random inputs, for a count of voxels other than the traced one, within
1e-3.
"""

import ast
import functools
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned
from standalone.checks import require
from standalone.exported import constant, departure, imported, tracing

PORT = pinned.unpacked(HERE, "trellis2mlx")
sys.path.insert(0, str(PORT))
from trellmlx.models.dinov3 import DINOv3ViT, load_dinov3_weights
from trellmlx.models.sparse_structure_decoder import SparseStructureDecoder
from trellmlx.weight_loader import load_weights

import native

WEIGHTS = HERE / "weights"
FUNCTIONS = HERE / "artifacts" / "image2mesh.trellis"
CELLS = 16**3
# The features at each level of the shape encoder, and of the decoders from last to first
WIDTHS = (64, 128, 256, 512, 1024)
rng = np.random.default_rng(0)


def normal(*shape: int, dtype: mx.Dtype = mx.float32) -> mx.array:
    return mx.array(rng.standard_normal(shape), dtype)


def rows(end: int, *shape: int) -> mx.array:
    return mx.array(rng.integers(0, end, shape), mx.int32)


def neighbors(count: int) -> mx.array:
    return rows(count + 1, count, 27)


def export(name: str, function, part, inputs, any_shape: bool = True) -> None:
    """`part` holds the function's weights. `inputs(count)` lists the inputs of each trace for a count of voxels."""
    folder = FUNCTIONS / f"{name}.mlx"
    with tracing(folder, function, part, any_shape=any_shape) as trace:
        for each in inputs(600):
            trace(*each)
    # A shapeless export can still contain the traced count.
    read = imported(folder)
    errors = {f"{name}, {len(each)} inputs": departure(read, function, *each) for each in inputs(500)}
    require(errors, 1e-3)
    mx.clear_cache()


def checkpoint(name: str) -> dict[str, mx.array]:
    return mx.load(str(WEIGHTS / "ckpts" / f"{name}.safetensors"))


def export_flow(name: str, file: str, channels: int, guided: bool, any_shape: bool = True) -> None:
    w = checkpoint(file)

    def inputs(count: int):
        count = count if any_shape else CELLS
        step = normal(count, channels), mx.array([500.0]), rows(32, count, 3)
        held = [normal(native.BLOCKS, native.HEADS, 1029, native.HEAD, dtype=mx.bfloat16) for _ in range(2)]
        return [(normal(1, 1029, 1024),), (*step, *held), *([step] if guided else [])]

    export(name, native.flow(w), w, inputs, any_shape)


def export_levels(name: str, stage, w: dict, inputs) -> None:
    for level in range(5):
        export(f"{name}.{level}", functools.partial(stage, level), w, functools.partial(inputs, level))


def decoder_inputs(level: int, count: int) -> list[tuple[mx.array, ...]]:
    if level == 0:
        return [(normal(count, 32), neighbors(count))]
    above = count // 2
    h = normal(above, 8 * WIDTHS[4 - level], dtype=mx.float16)
    x = normal(above, WIDTHS[5 - level], dtype=mx.float16)
    return [(h, x, rows(8 * above, count), neighbors(count))]


def encoder_inputs(level: int, count: int) -> list[tuple[mx.array, ...]]:
    x = normal(count, WIDTHS[level], dtype=mx.float16) if level else normal(count, 6)
    above = count // 2
    return [(x, neighbors(count), *([rows(count + 1, above, 8), neighbors(above)] if level < 4 else []))]


def main() -> None:
    shutil.rmtree(FUNCTIONS, ignore_errors=True)
    # The latents' mean and deviation, from the port's program
    scales = {
        node.targets[0].id: constant(ast.literal_eval(node.value.args[0]), mx.float32)
        for node in ast.parse((PORT / "generate.py").read_text()).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]).startswith(("SHAPE_SLAT_", "TEX_SLAT_"))
    }
    shape_scale = scales["SHAPE_SLAT_MEAN"], scales["SHAPE_SLAT_STD"]
    texture_scale = scales["TEX_SLAT_MEAN"], scales["TEX_SLAT_STD"]

    encoder = DINOv3ViT()
    load_dinov3_weights(encoder, str(WEIGHTS / "dinov3-vitl16"))
    export("encoder", encoder, encoder, lambda _: [(normal(1, 512, 512, 3),)], any_shape=False)
    del encoder

    export_flow("structure", "ss_flow_img_dit_1_3B_64_bf16", 8, guided=True, any_shape=False)
    coarse = SparseStructureDecoder()
    load_weights(coarse, str(next(WEIGHTS.glob("trellis-image-large/ckpts/*.safetensors"))), verbose=False)

    def occupied(tokens: mx.array) -> mx.array:
        logits = coarse(tokens.reshape(1, 16, 16, 16, 8).transpose(0, 4, 1, 2, 3))
        return logits.reshape(32, 2, 32, 2, 32, 2).max(axis=(1, 3, 5))

    export("structure-decoder", occupied, coarse, lambda _: [(normal(CELLS, 8),)], any_shape=False)

    export_flow("shape", "slat_flow_img2shape_dit_1_3B_512_bf16", 32, guided=True)
    export_flow("texture", "slat_flow_imgshape2tex_dit_1_3B_512_bf16", 64, guided=False)
    for name, file, scale in (
        ("shape-decoder", "shape_dec_next_dc_f16c32_fp16", shape_scale),
        ("texture-decoder", "tex_dec_next_dc_f16c32_fp16", texture_scale),
    ):
        w = checkpoint(file)
        export_levels(name, native.decoder_stages(w, *scale), w, decoder_inputs)
    w = checkpoint("shape_enc_next_dc_f16c32_fp16")
    export_levels("shape-encoder", native.encoder_stages(w, *shape_scale), w, encoder_inputs)


if __name__ == "__main__":
    main()
