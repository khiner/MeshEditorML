"""MusicCoCa's TensorFlow Lite graphs in MLX."""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from ai_edge_litert import schema_py_generated as schema

OPERATORS = {code: name for name, code in vars(schema.BuiltinOperator).items() if not name.startswith("_")}
TYPES = {
    schema.TensorType.FLOAT32: np.float32,
    schema.TensorType.INT32: np.int32,
    schema.TensorType.INT64: np.int64,
    schema.TensorType.BOOL: np.bool_,
}
# Float constants with more values are weights.
SMALL = 4096


def fully_connected(options, x: mx.array, weights: mx.array, bias=None) -> mx.array:
    if not options.keepNumDims:
        x = x.reshape(-1, weights.shape[1])
    x = x @ weights.T
    return x if bias is None else x + bias


def strided_slice(options, x, begin, end, strides):
    at = []
    for axis, (first, last, step) in enumerate(zip(begin.tolist(), end.tolist(), strides.tolist(), strict=True)):
        bit = 1 << axis
        if options.shrinkAxisMask & bit:
            at.append(first)
        else:
            at.append(slice(None if options.beginMask & bit else first, None if options.endMask & bit else last, step))
    return x[tuple(at)]


def sliced(_, x, begin, size):
    ends = [side if count < 0 else at + count for at, count, side in zip(begin, size, x.shape, strict=True)]
    return x[tuple(slice(int(at), int(end)) for at, end in zip(begin, ends, strict=True))]


def axes(axis) -> tuple[int, ...]:
    return tuple(np.atleast_1d(axis).tolist())


# Each takes the operator's options and inputs.
# Shapes, axes, indices and loop counters are numpy arrays, and the rest MLX arrays.
OPERATIONS = {
    "ADD": lambda _, a, b: a + b,
    "ARG_MAX": lambda _, x, axis: mx.argmax(x, int(axis)).astype(mx.int32),
    "ARG_MIN": lambda _, x, axis: mx.argmin(x, int(axis)).astype(mx.int32),
    "BATCH_MATMUL": lambda o, a, b: (a.swapaxes(-1, -2) if o.adjX else a) @ (b.swapaxes(-1, -2) if o.adjY else b),
    "CAST": lambda _, x: mx.array(x.astype(np.float32)),
    "COMPLEX_ABS": lambda _, x: mx.abs(x),
    "CONCATENATION": lambda o, *parts: mx.concatenate(parts, o.axis),
    "COS": lambda _, x: mx.cos(x),
    "CUMSUM": lambda _, x, axis: np.cumsum(x, int(axis), dtype=x.dtype),
    "EMBEDDING_LOOKUP": lambda _, ids, table: table[ids],
    "FULLY_CONNECTED": fully_connected,
    "GATHER": lambda o, x, at: mx.take(x, mx.array(at), o.axis),
    "GELU": lambda o, x: (nn.gelu_approx if o.approximate else nn.gelu)(x),
    "GREATER": lambda _, a, b: a > b,
    "GREATER_EQUAL": lambda _, a, b: a >= b,
    "LESS": lambda _, a, b: a < b,
    "LOG": lambda _, x: mx.log(x),
    "MAXIMUM": lambda _, a, b: np.maximum(a, b),
    "MINIMUM": lambda _, a, b: np.minimum(a, b),
    "MUL": lambda _, a, b: a * b,
    "ONE_HOT": lambda _, at, depth, on, off: mx.where(at[..., None] == mx.arange(int(depth)), on, off),
    "PACK": lambda o, *parts: (mx.stack if isinstance(parts[0], mx.array) else np.stack)(parts, o.axis),
    "PAD": lambda _, x, widths: mx.pad(x, widths.tolist()),
    "REDUCE_MAX": lambda o, x, axis: x.max(axes(axis), keepdims=o.keepDims),
    "RESHAPE": lambda _, x, shape: x.reshape(shape.tolist()),
    "RFFT2D": lambda _, x, lengths: mx.fft.rfft(x, int(lengths[1])),
    "RSQRT": lambda _, x: mx.rsqrt(x),
    "SELECT_V2": lambda _, chosen, a, b: mx.where(chosen, a, b),
    "SIN": lambda _, x: mx.sin(x),
    "SLICE": sliced,
    "SOFTMAX": lambda o, x: mx.softmax(o.beta * x, -1),
    "SQUARE": lambda _, x: x * x,
    "STRIDED_SLICE": strided_slice,
    "SUB": lambda _, a, b: a - b,
    "SUM": lambda o, x, axis: x.sum(axes(axis), keepdims=o.keepDims),
    "TANH": lambda _, x: mx.tanh(x),
    "TRANSPOSE": lambda _, x, order: mx.transpose(x, order.tolist()),
}


class Graph:
    """A graph with one output, called with its inputs. It computes at 32 bits from weights of type `stored`."""

    def __init__(self, file: Path, stored: mx.Dtype = mx.float32) -> None:
        model = schema.ModelT.InitFromPackedBuf(file.read_bytes(), 0)
        self.graphs, self.weights, self.constants = model.subgraphs, {}, []
        codes = [max(code.builtinCode, code.deprecatedBuiltinCode) for code in model.operatorCodes]
        self.names = [OPERATORS[code] for code in codes]
        for graph in self.graphs:
            constants = {}
            for index, tensor in enumerate(graph.tensors):
                data = model.buffers[tensor.buffer].data
                if data is None:
                    continue
                values = data.view(TYPES[tensor.type]).reshape([] if tensor.shape is None else tensor.shape)
                if values.dtype != np.float32:
                    constants[index] = values
                elif (values == values.flat[0]).all():
                    constants[index] = mx.array(values.flat[0])
                elif values.size > SMALL:
                    # Tensors of several shapes may share a buffer.
                    self.weights[str(tensor.buffer)] = mx.array(values.ravel()).astype(stored)
                else:
                    constants[index] = mx.array(values)
            self.constants.append(constants)

    def __call__(self, *inputs: mx.array) -> mx.array:
        (output,) = self.run(0, inputs)
        return output

    def run(self, number: int, inputs) -> list:
        graph, constants = self.graphs[number], self.constants[number]
        held = dict(zip(graph.inputs.tolist(), inputs, strict=True))

        def read(index: int):
            if index < 0:
                return None
            if index in held:
                return held[index]
            tensor = graph.tensors[index]
            shape = [] if tensor.shape is None else tensor.shape.tolist()
            if index not in constants:
                return self.weights[str(tensor.buffer)].astype(mx.float32).reshape(shape)
            values = constants[index]
            return mx.broadcast_to(values, shape) if isinstance(values, mx.array) else values

        for operator in graph.operators:
            name, given = self.names[operator.opcodeIndex], [read(int(index)) for index in operator.inputs]
            if name == "WHILE":
                loop = operator.builtinOptions
                while self.run(loop.condSubgraphIndex, given)[0]:
                    given = self.run(loop.bodySubgraphIndex, given)
                results = given
            else:
                results = [OPERATIONS[name](operator.builtinOptions, *given)]
            held.update(zip(operator.outputs.tolist(), results, strict=True))
        return [read(int(index)) for index in graph.outputs]
