# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "ai-edge-litert>=2.5",
#     "einops>=0.8",
#     "flatbuffers>=25",
#     "flax>=0.12",
#     "librosa>=0.11",
#     "mlx==0.32.5",
#     "numpy>=2",
#     "protobuf>=7.36",
#     "resampy>=0.4",
#     "safetensors>=0.8",
#     "sentencepiece>=0.2",
#     "sequence-layers[mlx]>=0.3",
#     "soundfile>=0.13",
# ]
# ///
"""Regenerate `artifacts/`: the stream's functions and its text encoder's vocabulary.

`text2musicstream.text.mlx`: a prompt's token ids and their mask, each (1, 128) int32 -> its style (768)
`text2musicstream.clip.mlx`: 10 s of mono sound at 16 kHz (1, 160000) -> its style (768), before normalization
`text2musicstream.style.mlx`: a style (768) -> its tokens (12)
`text2musicstream.start.mlx`: a seed (1) uint32 -> the state before the first frame, as one array per type
`text2musicstream.frame.mlx`: what steers the frame (141) int32, the controls (5), the state -> 40 ms of stereo sound
  at 48 kHz (1920, 2), the next state. The first input is the style's tokens, then a number per MIDI pitch and one for
  drums, all -1 where not given. The controls are temperature, top-k and the guidance of the style, notes and drums.
`text2musicstream.vocab`: a line per token in number order, as its score, a tab and its text
`text2musicstream.charsmap`: SentencePiece's normalization table, as its model file holds it

The check runs the project's own system beside the frame function, and needs the same tokens and the same sound. It
compares the styles and their tokens with the original TensorFlow Lite graphs' for text and sound.
"""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from standalone import pinned
from standalone.checks import require, run_export
from standalone.exported import imported, relative_error, tracing

ARTIFACTS = HERE / "artifacts"
WEIGHTS = HERE / "weights"
MUSICCOCA = WEIGHTS / "resources" / "musiccoca"
sys.path.insert(0, str(pinned.unpacked(HERE, "magenta-realtime")))
from magenta_rt import paths
from magenta_rt.mlx.export import _discretize_cfg_token, _flatten_state, _unflatten_state, make_arrays_contiguous
from magenta_rt.mlx.system import MagentaRTSystem, _float_samples_to_int16
from magenta_rt.musiccoca import MusicCoCa
from sentencepiece import SentencePieceProcessor, sentencepiece_model_pb2
from sequence_layers import mlx as sl
from sequence_layers.mlx._src import convolution

from native import Graph

# The number a conditioning value of zero has in the model's vocabulary
FIRST = 7
STYLE, STEERING = 12, 141
TEXT, CLIP, WIDTH = 128, 160_000, 768
RATE = 48_000
SEED = 42  # The project's fixed seed
# MLX computes a convolution of at most this many windows in less time as a matrix product.
WINDOWS = 1000
PROMPTS = (
    "disco funk",
    "Solo piano, melancholic",
    "",
    "80's synth-pop, 120 bpm!",
    "caf\u00e9 \u00e9lectronique \u2014 na\u00efve",
    "\u65e5\u672c\u306e\u97f3\u697d \uff5e with a koto",
    "  drum & bass\t(fast)\n",
    "lo-fi hip hop beats to relax/study to; warm vinyl crackle, jazzy Rhodes chords and a slow, swung drum loop " * 4,
)


def system() -> MagentaRTSystem:
    paths.set_magenta_home(WEIGHTS)
    return MagentaRTSystem(size="mrt2_small", bits=None, checkpoint="mrt2_small.safetensors")


class Packed:
    """A state as one flat array per type"""

    def __init__(self, state) -> None:
        flat, self.structure = _flatten_state(state)
        self.parts = [(array.dtype, array.shape, array.size) for array in flat]
        self.types = list(dict.fromkeys(dtype for dtype, _, _ in self.parts))

    def pack(self, state) -> list[mx.array]:
        flat = [(dtype, array) for (dtype, _, _), array in zip(self.parts, _flatten_state(state)[0], strict=True)]
        return [
            mx.concatenate([a.astype(kind).reshape(-1) for dtype, a in flat if dtype == kind]) for kind in self.types
        ]

    def unpack(self, arrays):
        at, flat = dict.fromkeys(self.types, 0), []
        held = dict(zip(self.types, arrays, strict=True))
        for dtype, shape, size in self.parts:
            flat.append(held[dtype][at[dtype] : at[dtype] + size].reshape(shape))
            at[dtype] += size
        return _unflatten_state(flat, self.structure)


def initial(sampler):
    return sampler.get_initial_state(
        1, sl.ChannelSpec(shape=(STEERING + 3,), dtype=mx.int32), training=False, constants={}
    )


def windows(x: mx.array, height: int, width: int) -> mx.array:
    """(N, H, W, C) -> (N, H - height + 1, W - width + 1, height * width * C), each window as one row"""
    n, h, w, c = x.shape
    shape = (n, h - height + 1, w - width + 1, height, width, c)
    return mx.as_strided(x, shape, (h * w * c, w * c, c, w * c, c, 1)).reshape(*shape[:3], -1)


@contextmanager
def products() -> Iterator[None]:
    """While open, a traced convolution of at most WINDOWS windows is a matrix product over them."""
    conv, transposed = convolution._conv, mx.conv_transpose2d

    def plain(dilation, groups) -> bool:
        return groups == 1 and tuple(dilation) == (1, 1)

    def product(x: mx.array, kernel: mx.array) -> mx.array:
        return windows(x, *kernel.shape[1:3]) @ kernel.reshape(len(kernel), -1).T

    def conv_product(values, kernel, strides, dilation_rate, groups):
        (n, h, w, _), (_, height, width, _) = values.shape, kernel.shape
        few = n * (h - height + 1) * (w - width + 1) <= WINDOWS
        if few and tuple(strides) == (1, 1) and plain(dilation_rate, groups):
            return product(values, kernel)
        return conv(values, kernel, strides, dilation_rate, groups)

    def transposed_product(x, kernel, stride, padding, dilation, groups):
        (n, h, w, c), (_, height, width, _) = x.shape, kernel.shape
        rows, columns = (h - 1) * stride[0] + 1, (w - 1) * stride[1] + 1
        few = n * (rows + height - 1) * (columns + width - 1) <= WINDOWS
        if not (few and padding == 0 and plain(dilation, groups)):
            return transposed(x, kernel, stride=stride, padding=padding, dilation=dilation, groups=groups)
        # Its inputs lie a stride apart among zeros and it reads the kernel reversed: reverse the inputs and the result.
        spread = mx.zeros((n, rows + 2 * (height - 1), columns + 2 * (width - 1), c), x.dtype)
        down, across = slice(height - 1, height - 1 + rows, stride[0]), slice(width - 1, width - 1 + columns, stride[1])
        spread[:, down, across] = x[:, ::-1, ::-1]
        return product(spread, kernel)[:, ::-1, ::-1]

    convolution._conv, mx.conv_transpose2d = conv_product, transposed_product
    try:
        yield
    finally:
        convolution._conv, mx.conv_transpose2d = conv, transposed


def text_ids(prompt: str) -> tuple[mx.array, mx.array]:
    ids = [1, *SentencePieceProcessor(model_file=str(MUSICCOCA / "spm.model")).encode(prompt.lower())[: TEXT - 1]]
    count = len(ids)
    return mx.array([ids + [0] * (TEXT - count)]), mx.array([[1] * count + [0] * (TEXT - count)])


def normalized(text: bytes, table: bytes) -> bytes:
    """The text with the longest sequences that `text2musicstream.charsmap` holds replaced, as the app computes it"""
    size = int.from_bytes(table[:4], "little")
    units, replacements = memoryview(table)[4 : 4 + size].cast("I"), table[4 + size :]
    result = b""
    while text:
        node, length, replacement = 0, 1, text[:1]
        for count, byte in enumerate(text, 1):
            node ^= (units[node] >> 10) << ((units[node] & 512) >> 6) ^ byte
            if node >= len(units) or units[node] & 0x800000FF != byte:
                break
            if units[node] >> 8 & 1:
                start = units[node ^ (units[node] >> 10) << ((units[node] & 512) >> 6)] & 0x7FFFFFFF
                length, replacement = count, replacements[start : replacements.index(b"\0", start)]
        result += replacement
        text = text[length:]
    return result


def tokenized(text: str, pieces: dict[str, tuple[int, float]], charsmap: bytes) -> list[int]:
    """The ids as the app computes them from `text2musicstream.vocab` and `text2musicstream.charsmap`"""
    words = normalized(text.encode(), charsmap).decode().split(" ")
    text = "".join("\u2581" + word for word in words if word)
    unknown = min(score for _, score in pieces.values()) - 10
    best = [(0.0, 0, None)] + [(-np.inf, 0, None)] * len(text)
    for end in range(1, len(text) + 1):
        for start in range(max(0, end - max(map(len, pieces))), end):
            number, score = pieces.get(text[start:end], (None, unknown if end - start == 1 else -np.inf))
            if best[start][0] + score > best[end][0]:
                best[end] = (best[start][0] + score, start, number)
    ids, end = [], len(text)
    while end:
        _, start, number = best[end]
        # The numbers of the 256 bytes follow the three control tokens'.
        ids[:0] = [number] if number is not None else [3 + byte for byte in text[start:end].encode()]
        end = start
    return ids


def export() -> None:
    sampler = system()._sampler
    levels = sampler.spectrostream.quantizer
    # A frame has tokens for the first of the quantizer's levels only.
    levels.embedding = levels.embedding[: levels.config.num_expected_input_codes]
    make_arrays_contiguous(sampler)
    # The last layer converts the sound to 16-bit integers at half its level.
    layers = sampler.layers[:-1]
    packed = Packed(initial(sampler)[:-1])

    def start(seed: mx.array) -> list[mx.array]:
        def seeded(array: mx.array) -> mx.array:
            is_key = array.dtype == mx.uint32 and array.shape == (1, 2)
            return mx.concatenate([mx.zeros((1,), mx.uint32), seed])[None] if is_key else array

        flat, structure = _flatten_state(initial(sampler)[:-1])
        return packed.pack(_unflatten_state([seeded(array) for array in flat], structure))

    def frame(steering: mx.array, controls: mx.array, *arrays) -> list[mx.array]:
        guidance = [
            _discretize_cfg_token(controls[2 + i : 3 + i], step, bins, FIRST - 1)
            for i, (step, bins) in enumerate(((0.2, 40), (0.2, 40), (1.0, 8)))
        ]
        x = mx.concatenate([steering + FIRST, *guidance])[None, None]
        x, state = sl.Sequence(x, mx.ones((1, 1), dtype=mx.bool_)), []
        constants = {"temperature": controls[:1], "top_k": controls[1:2].astype(mx.int32)}
        for layer, held in zip(layers, packed.unpack(arrays), strict=True):
            x, held = layer.step(x, held, training=False, constants=constants)
            state.append(held)
        return [mx.clip(0.5 * x.values[0].astype(mx.float32), -1, 1), *packed.pack(tuple(state))]

    text, mapper = (Graph(MUSICCOCA / f"{name}.tflite", mx.float16) for name in ("text_encoder", "mapper"))
    listened = [Graph(MUSICCOCA / "audio_preprocessor.tflite"), Graph(MUSICCOCA / "music_encoder.tflite", mx.float16)]
    quantizer = Graph(MUSICCOCA / "pretrained_vector_quantizer.tflite", mx.float16)
    # The mapper takes a text's style to a sound's, from noise that the project draws with a fixed seed.
    noise = mx.array(np.random.RandomState(0).randn(1, WIDTH).astype(np.float32))

    def unit(style: mx.array) -> mx.array:
        return style / mx.linalg.norm(style)

    with tracing(
        ARTIFACTS / "text2musicstream.text.mlx",
        lambda ids, mask: unit(mapper(text(ids, 1 - mask.astype(mx.float32)), noise)[0]),
        text.weights,
        mapper.weights,
    ) as trace:
        trace(*text_ids(PROMPTS[0]))
    with tracing(
        ARTIFACTS / "text2musicstream.clip.mlx",
        lambda sound: listened[1](listened[0](sound))[0],
        *(graph.weights for graph in listened),
    ) as trace:
        trace(mx.zeros((1, CLIP)))
    with tracing(
        ARTIFACTS / "text2musicstream.style.mlx",
        lambda style: quantizer(unit(style)[None]).reshape(STYLE),
        quantizer.weights,
    ) as trace:
        trace(mx.ones((WIDTH,)))
    with tracing(ARTIFACTS / "text2musicstream.start.mlx", start, sampler) as trace:
        trace(mx.array([SEED], mx.uint32))
    with products(), tracing(ARTIFACTS / "text2musicstream.frame.mlx", frame, sampler) as trace:
        trace(mx.zeros((STEERING,), mx.int32), mx.ones((5,)), *start(mx.array([SEED], mx.uint32)))

    model = sentencepiece_model_pb2.ModelProto.FromString((MUSICCOCA / "spm.model").read_bytes())
    vocabulary = "".join(f"{piece.score}\t{piece.piece}\n" for piece in model.pieces)
    (ARTIFACTS / "text2musicstream.vocab").write_text(vocabulary)
    (ARTIFACTS / "text2musicstream.charsmap").write_bytes(model.normalizer_spec.precompiled_charsmap)


def check() -> None:
    text, clip, style = (imported(ARTIFACTS / f"text2musicstream.{part}.mlx") for part in ("text", "clip", "style"))
    paths.set_magenta_home(WEIGHTS)
    original = MusicCoCa()
    spm = SentencePieceProcessor(model_file=str(MUSICCOCA / "spm.model"))
    lines = [line.split("\t") for line in (ARTIFACTS / "text2musicstream.vocab").read_text().split("\n")[:-1]]
    # The first 259 tokens are the control tokens and the bytes, which no text spells.
    pieces = {piece: (number, float(score)) for number, (score, piece) in enumerate(lines) if number >= 259}
    charsmap = (ARTIFACTS / "text2musicstream.charsmap").read_bytes()
    errors = {}
    styles = []
    for prompt in PROMPTS:
        if tokenized(prompt.lower(), pieces, charsmap) != spm.encode(prompt.lower()):
            sys.exit(f"other token ids than SentencePiece's: {prompt!r}")
        theirs = original.embed(prompt, use_mapper=True)
        errors[f"style of {prompt[:30]!r}"] = relative_error(text(*text_ids(prompt))[0], theirs)
        styles.append((text(*text_ids(prompt))[0], theirs))
    times = np.arange(CLIP) / 16_000
    for name, sound in {
        "a chord": sum(np.sin(2 * np.pi * hertz * times) for hertz in (220, 277, 330))
        * 0.2
        * np.exp(-(times % 0.5) * 6),
        "noise": 0.1 * np.random.RandomState(0).randn(CLIP),
        "silence": np.zeros(CLIP),
    }.items():
        sound = sound.astype(np.float32)
        theirs = original._embed_batch_clips(sound[None])[0]
        errors[f"style of {name}"] = relative_error(clip(mx.array(sound[None]))[0], theirs)
        styles.append((clip(mx.array(sound[None]))[0], theirs))
    require(errors, 5e-3)
    for ours, theirs in styles:
        ours, theirs = np.array(style(ours)[0]).tolist(), original.tokenize(theirs).tolist()
        if ours != theirs:
            sys.exit(f"style tokens {ours} differ from {theirs}")

    # Two prompts and settings, with the state carried from one to the next
    reference = system()
    start, frame = (imported(ARTIFACTS / f"text2musicstream.{part}.mlx") for part in ("start", "frame"))
    # MLX rounds a product with transposed weights differently, so give the project's the layout of the exported ones.
    make_arrays_contiguous(reference._sampler)
    mx.disable_compile()
    # The app computes a frame's float32 products exactly.
    mx.config.update("MLX_ENABLE_TF32", 0)
    packed = Packed(initial(reference._sampler)[:-1])
    arrays, state = start(mx.array([SEED], mx.uint32)), None
    for prompt, temperature, top_k, guided in (
        (PROMPTS[0], 1.3, 40, {"musiccoca": 3.0, "notes": 1.0, "drums": 1.0}),
        (PROMPTS[1], 1.0, 200, {"musiccoca": 5.0, "notes": 0.4, "drums": 0.0}),
    ):
        tokens = original.tokenize(original.embed(prompt, use_mapper=True)).tolist()
        steering = mx.array(tokens + [-1] * (STEERING - STYLE), mx.int32)
        ours, theirs = [], []
        for count in range(125):
            sound, state = reference.generate(
                {"mulan_tokens_25hz": tokens}, guided, temperature, top_k, frames=1, state=state
            )
            theirs.append(sound.samples)
            sound, *arrays = frame(steering, mx.array([temperature, top_k, *guided.values()]), *arrays)
            mx.eval(sound, arrays)
            # The project's sound is in 16 bits.
            ours.append(np.array(_float_samples_to_int16(sound, gain=1.0)) / 32768)
            for a, b in zip(_flatten_state(packed.unpack(arrays))[0], _flatten_state(state[:-1])[0], strict=True):
                if a.shape == (1, 1, STYLE) and not mx.array_equal(a, b.astype(a.dtype)):
                    sys.exit(f"frame {count}: other tokens than the project's")
        require({f"5 s of {prompt!r}": relative_error(np.concatenate(ours), np.concatenate(theirs))}, 1e-3)


if __name__ == "__main__":
    run_export(__doc__, export, check)
