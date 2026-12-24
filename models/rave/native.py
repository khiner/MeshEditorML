"""A pretrained RAVE file as a function of a block of audio, its random draws and its state.

The files come from several versions of RAVE's exporter, whose encode and decode code differ. So this runs each file's
own TorchScript graph and records the steps that depend on the inputs, instead of porting every version.
"""

import math
import operator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

import torch
from torch import fft, fx, nn
from torch.nn import functional as F
from torch.utils._pytree import tree_any, tree_map_only

WEIGHTS = Path(__file__).parent / "weights"
STATES = ("pad", "cache", "last_z")  # Names of the buffers that a file updates in each block
# BNNS reads the weights of a convolution to one frame at a third of the rate when they are more values than this
# (measured on an M5 Ultra), so `Trace.conv1d` records such a convolution in parts of its output channels.
ONE_READ = 2**21

TIMBRES = {
    "guitar_iil": ("guitar_iil_b2048_r48000_z16.ts", 48000),
    "sax_soprano_franziskaschroeder": ("sax_soprano_franziskaschroeder_b2048_r48000_z20.ts", 48000),
    "organ_archive": ("organ_archive_b2048_r48000_z16.ts", 48000),
    "organ_archive_b512": ("checkpoints/organ_archive_b512_r48000/version_1/checkpoints/last.ckpt", 48000),
    "organ_bach": ("organ_bach_b2048_r48000_z16.ts", 48000),
    "mrp_strengjavera": ("mrp_strengjavera_b2048_r44100_z16.ts", 44100),
    "voice_vocalset": ("voice_vocalset_b2048_r48000_z16.ts", 48000),
    "voice_hifitts": ("voice_hifitts_b2048_r48000_z16.ts", 48000),
    "voice_jvs": ("voice_jvs_b2048_r44100_z16.ts", 44100),
    "voice_vctk": ("voice_vctk_b2048_r44100_z22.ts", 44100),
    "voice-multi": ("voice-multi-b2048-r48000-z11.ts", 48000),
    "birds_motherbird": ("birds_motherbird_b2048_r48000_z16.ts", 48000),
    "birds_pluma": ("birds_pluma_b2048_r48000_z12.ts", 48000),
    "birds_dawnchorus": ("birds_dawnchorus_b2048_r48000_z8.ts", 48000),
    "water_pondbrain": ("water_pondbrain_b2048_r48000_z16.ts", 48000),
    "humpbacks_pondbrain": ("humpbacks_pondbrain_b2048_r48000_z20.ts", 48000),
    "marinemammals_pondbrain": ("marinemammals_pondbrain_b2048_r48000_z20.ts", 48000),
    "magnets": ("magnets_b2048_r48000_z8.ts", 48000),
    "crozzoli_bigensemblesmusic": ("crozzoli_bigensemblesmusic_18d.ts", 48000),
}


def load(timbre: str) -> torch.jit.ScriptModule:
    """The timbre's network, with silent state in place of the state it was exported with."""
    file = WEIGHTS / TIMBRES[timbre][0]
    scripted = checkpoint(file) if file.suffix == ".ckpt" else torch.jit.load(file, map_location="cpu")
    for module in scripted.modules():
        for name in STATES:
            if isinstance(getattr(module, name, None), torch.Tensor):
                getattr(module, name).zero_()
    return scripted


def checkpoint(file: Path) -> torch.jit.ScriptModule:
    """A training checkpoint of the network that `birds_dawnchorus` also has, in that file's graph."""
    scripted = torch.jit.load(WEIGHTS / TIMBRES["birds_dawnchorus"][0], map_location="cpu")
    stored = torch.load(file, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    for name, value in scripted.state_dict().items():
        if f"{name}_g" in stored:
            value.copy_(torch._weight_norm(stored[f"{name}_v"], stored[f"{name}_g"], 0))
        elif name in stored:
            value.copy_(stored[name])
    # RAVE's exporter keeps the latent dimensions that hold 95% of the variance, rounded up to a power of two.
    held = int((stored["fidelity"] > 0.95).nonzero()[0])
    scripted.latent_size = 2 ** math.ceil(math.log2(held))
    scripted.signs = torch.ones(scripted.latent_size)
    return scripted


def convolutions(scripted: torch.jit.ScriptModule) -> list[torch.jit.ScriptModule]:
    """The filter bank and the encoder's downsampling convolutions."""
    rave = getattr(scripted, "_rave", scripted)
    encoder = [m for m in rave.encoder.modules() if m.original_name == "CachedConv1d" and m.stride[0] > 1]
    return [rave.pqmf.forward_conv, *encoder]


def block_of(scripted: torch.jit.ScriptModule) -> int:
    """The samples of one latent frame, the least that the network can process."""
    return math.prod(conv.stride[0] for conv in convolutions(scripted))


def align(scripted: torch.jit.ScriptModule) -> int:
    """Shorten the downsampling convolutions' caches to what their kernels need, which moves each frame from the start
    of its block to the end. Return how many samples earlier the output is."""
    samples, scale = 0, 1
    bank, *encoder = convolutions(scripted)
    for conv in [bank, *encoder]:
        (stride,), (_, channels, kernel) = conv.stride, conv.weight.shape
        samples += (conv.cache.padding - (kernel - stride)) * scale
        scale *= stride
        conv.cache.padding = kernel - stride
        conv.cache.pad = torch.zeros(1, channels * conv.groups, kernel - stride)
    # The filter bank negates its odd bands in every other frame.
    if samples // bank.stride[0] % 2:
        bank.weight.data[1::2] *= -1
    return samples


@dataclass
class Traced:
    """A value that depends on the inputs."""

    node: fx.Node
    value: torch.Tensor  # What it holds in the traced run
    state: tuple[int, str] | None = None  # Its key, if it is a whole state
    whole: Self | None = None  # The value it is the first part of

    def __bool__(self) -> bool:
        raise TypeError("a branch depends on the inputs")


def values_of(given):
    return tree_map_only(Traced, lambda traced: traced.value, given)


class Trace:
    """`module` maps `inputs` to the audio out and the new value of each state, in the order of the states' inputs."""

    def __init__(self, scripted: torch.jit.ScriptModule, block: int):
        self.root, self.graph = nn.Module(), fx.Graph()
        self.inputs: dict[str, torch.Tensor] = {}  # `audio`, and each `normal_N` or `uniform_N` draw and `state_N`
        self.last_input = self.graph._root
        self.states: dict[tuple[int, str], Traced] = {}  # The current value of each module's buffer
        processed = self.method(scripted, "forward", [self.input("audio", torch.zeros(1, 1, block))])
        self.graph.output((processed.node, *(state.node for state in self.states.values())))
        self.module = fx.GraphModule(self.root, self.graph)

    def input(self, kind: str, value: torch.Tensor) -> Traced:
        name = kind if kind == "audio" else f"{kind}_{sum(given.startswith(kind) for given in self.inputs)}"
        self.inputs[name] = value
        with self.graph.inserting_after(self.last_input):
            self.last_input = self.graph.placeholder(name)
        return Traced(self.last_input, value)

    def state(self, module: torch.jit.ScriptModule, buffer: str) -> Traced:
        key = id(module), buffer
        if key not in self.states:
            silent = torch.zeros(1, *getattr(module, buffer).shape[1:])
            self.states[key] = self.input("state", silent)
        return replace(self.states[key], state=key)

    def constant(self, value: torch.Tensor) -> fx.Node:
        name = f"constant_{len(self.root._buffers)}"
        self.root.register_buffer(name, value.detach().clone())
        return self.graph.get_attr(name)

    def call(self, function, *given, **named):
        """Record the call only if an argument depends on the inputs."""
        result = function(*values_of(given), **named)
        if not tree_any(lambda leaf: isinstance(leaf, Traced), given):
            return result
        nodes = tree_map_only(Traced, lambda traced: traced.node, given)
        node = self.graph.call_function(function, tree_map_only(torch.Tensor, self.constant, nodes), named)
        if isinstance(result, torch.Tensor):
            return Traced(node, result)
        assert isinstance(result, list | tuple), function
        parts = [self.graph.call_function(operator.getitem, (node, index)) for index in range(len(result))]
        return [Traced(part, value) for part, value in zip(parts, result, strict=True)]

    def method(self, module: torch.jit.ScriptModule, name: str, given: list):
        (result,) = self.block(module._c._get_method(name).graph, [module, *given], {})
        return result

    def block(self, block, given: list, values: dict) -> list:
        values.update(zip((value.debugName() for value in block.inputs()), given, strict=True))
        for node in block.nodes():
            results = self.step(node, [values[value.debugName()] for value in node.inputs()], values)
            values.update(zip((value.debugName() for value in node.outputs()), results, strict=True))
        return [values[value.debugName()] for value in block.outputs()]

    def step(self, node, given: list, values: dict) -> list:
        match node.kind().split("::"):
            case ["prim", "Constant"]:
                function = node.hasAttribute("name")
                return [node.s("name") if function else node.outputsAt(0).toIValue()]
            case ["prim", "GetAttr"]:
                module, name = given[0], node.s("name")
                value = getattr(module, name)
                return [self.state(module, name) if name in STATES and isinstance(value, torch.Tensor) else value]
            case ["prim", "SetAttr"]:
                setattr(given[0], node.s("name"), given[1])
                return []
            case ["prim", "CallMethod"]:
                return [self.method(given[0], node.s("name"), given[1:])]
            case ["prim", "CallFunction"]:
                return [getattr(self, given[0])(*given[1:])]
            case ["prim", "If"]:
                return self.block(list(node.blocks())[0 if given[0] else 1], [], values)
            case ["prim", "Loop"]:
                trips, more, *carried = given
                (body,) = node.blocks()
                for trip in range(trips):
                    if more:
                        more, *carried = self.block(body, [trip, *carried], values)
                return carried
            case ["prim", "ListConstruct"]:
                return [list(given)]
            case ["prim", "TupleConstruct"]:
                return [tuple(given)]
            case ["prim", "DictConstruct"]:
                return [dict(zip(given[::2], given[1::2], strict=True))]
            case ["prim", "ListUnpack" | "TupleUnpack"]:
                return list(given[0])
            case ["prim", "TupleIndex"] | ["aten", "__getitem__"]:
                return [given[0][given[1]]]
            case ["prim", "unchecked_cast"] | ["aten", "detach"]:
                return [given[0]]
            case ["aten", "to" | "type_as"] if isinstance(given[0], Traced):
                return [given[0]]
            case ["prim", "device"]:
                return [torch.device("cpu")]
            case ["aten", "append"]:
                given[0].append(given[1])
                return [given[0]]
            case ["aten", "len"]:
                return [len(given[0])]
            case ["aten", "Bool"]:
                return [bool(given[0])]
            case ["aten", "__is__" | "__isnot__" as name]:
                return [(given[0] is given[1]) == (name == "__is__")]
            case ["aten", "eq" | "add" | "__contains__" as name] if isinstance(given[0], str | list | dict):
                return [getattr(operator, name.strip("_"))(*given)]
            case ["aten", "size"]:
                shape = list(values_of(given[0]).shape)
                return [shape[given[1]] if given[1:] else shape]
            case ["aten", "dim"]:
                return [values_of(given[0]).dim()]
            case ["aten", "zeros_like" | "ones_like" as name]:
                return [getattr(torch, name)(values_of(given[0]))]
            case ["aten", "new_zeros"]:
                return [torch.zeros(given[1])]
            case ["aten", "randn_like"]:
                return [self.input("normal", torch.randn_like(values_of(given[0])))]
            case ["aten", "rand_like"]:
                return [self.input("uniform", torch.rand_like(values_of(given[0])))]
            case ["aten", "randn"]:
                return [self.input("normal", torch.randn(given[0]))]
            case ["aten", "slice"] if isinstance(given[0], list):
                return [given[0][slice(*given[1:])]]
            case ["aten", "slice"] if isinstance(given[0], Traced):
                return [self.slice(*given)]
            case ["aten", "copy_"] if isinstance(given[0], Traced):
                self.states[given[0].state] = given[1]
                return [given[1]]
            case ["aten", "add_"] if isinstance(given[0], Traced):
                return [self.add_to_slice(given[0], given[1])]
            case ["aten", "index"] if isinstance(given[0], Traced):
                values, (_, index) = given
                return [self.call(torch.index_select, values, 1, index)]
            case ["aten", "conv1d"] if isinstance(given[0], Traced):
                return [self.conv1d(*given)]
            case ["aten", "conv_transpose1d"] if isinstance(given[0], Traced):
                return [self.conv_transpose1d(*given)]
            case ["aten", name]:
                schema = torch._C.parse_schema(node.schema())
                function = getattr(getattr(torch.ops.aten, name), schema.overload_name or "default")
                named = {a.name: value for a, value in zip(schema.arguments, given, strict=True) if a.kwarg_only}
                return [self.call(function, *given[: len(given) - len(named)], **named)]
        raise NotImplementedError(str(node))

    def slice(self, whole: Traced, axis: int, start: int | None, end: int | None, step: int) -> Traced:
        if whole.state and axis == 0:  # The files keep a state for each of 64 batches.
            return whole
        part = self.call(torch.ops.aten.slice, whole, axis, start, end, step)
        part.whole = None if start else whole
        return part

    def add_to_slice(self, part: Traced, added) -> Traced:
        """The files add a transposed convolution's cache to the start of its output in place."""
        total, whole = self.call(torch.add, part, added), part.whole
        rest = self.call(torch.ops.aten.slice, whole, -1, part.value.shape[-1], None, 1)
        joined = self.call(torch.cat, [total, rest], -1)
        whole.node, whole.value = joined.node, joined.value
        return total

    def conv1d(self, x: Traced, weight, bias, stride, padding, dilation, groups) -> Traced:
        given = stride, padding, dilation, groups
        frames = F.conv1d(x.value, weight, bias, *given).shape[-1]
        count = math.ceil(weight.numel() / ONE_READ) if frames == 1 and groups == 1 else 1
        biases = [None] * count if bias is None else bias.chunk(count)
        parts = zip(weight.chunk(count), biases, strict=True)
        return self.joined([self.call(F.conv1d, x, part, shift, *given) for part, shift in parts], 1)

    def joined(self, parts: list[Traced], axis: int) -> Traced:
        return self.call(torch.cat, parts, axis) if len(parts) > 1 else parts[0]

    def conv_transpose1d(self, x: Traced, weight, bias, stride, padding, output_padding, groups, dilation) -> Traced:
        given = stride, padding, output_padding, groups, dilation
        if x.value.shape[-1] > 1 or given[1:] != ([0], [0], 1, [1]):
            return self.call(F.conv_transpose1d, x, weight, bias, *given)
        # Of one frame, each output sample is a sum over the input channels, which `conv1d` records in the faster form.
        _, channels, kernel = weight.shape
        every = weight.permute(1, 2, 0).reshape(channels * kernel, -1, 1)
        shifts = None if bias is None else bias.repeat_interleave(kernel)
        return self.call(torch.reshape, self.conv1d(x, every, shifts, [1], [0], [1], 1), (1, channels, kernel))

    # The functions that the files call

    def leaky_relu(self, x: Traced, slope: float, _in_place: bool) -> Traced:
        return self.call(F.leaky_relu, x, slope)

    def batch_norm(self, x: Traced, mean, variance, scale, shift, *_) -> Traced:
        return self.call(F.batch_norm, x, mean, variance, scale, shift)

    def mod_sigmoid(self, x: Traced) -> Traced:
        return self.call(lambda x: 2 * torch.sigmoid(x) ** 2.3 + 1e-7, x)

    def reverse_half(self, x: Traced) -> Traced:
        mask = torch.ones(x.value.shape[1:])
        mask[1::2, ::2] = -1
        return self.call(torch.mul, x, mask)

    def amp_to_impulse_response(self, amplitudes: Traced, size) -> Traced:
        """The windowed inverse transform of each band's amplitude, as a matrix, since it is linear."""
        response = fft.irfft(torch.eye(amplitudes.value.shape[-1]))
        length = response.shape[-1]
        response = response.roll(length // 2, -1) * torch.hann_window(length)
        response = F.pad(response, (0, int(size) - length)).roll(-length // 2, -1)
        return self.call(torch.matmul, amplitudes, response)

    def fft_convolve(self, signal: Traced, kernel: Traced) -> Traced:
        """The convolution of each frame with its own kernel, cut at the frame's length."""
        length = signal.value.shape[-1]
        frames = signal.value.numel() // length

        # A grouped convolution with each frame's kernel as its group's weights, which BNNS runs 60 times faster than
        # a matrix product with the frame's delayed samples.
        def convolve(signal, kernel):
            before = F.pad(signal, (length - 1, 0)).reshape(1, frames, -1)
            return F.conv1d(before, kernel.flip(-1).reshape(frames, 1, length), groups=frames).reshape(signal.shape)

        return self.call(convolve, signal, kernel)
