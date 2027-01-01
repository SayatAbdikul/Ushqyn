"""Import sequential INT8 TFLite classifiers, independently of file identities.

The program ends at the class scores. Both output modes have the same checked
Softmax boundary. Chip-specific limits apply after the graph is compacted and
tiled, since a large logical tensor need not reside on chip all at once.
"""
from hashlib import sha256
from math import prod
from pathlib import Path
import struct

import numpy as np
import tflite as tf

from quantization import Quantization
from static_pipeline import Layer, Program, Tensor
from tflite_int8 import _parameters


Op = tf.BuiltinOperator
Type = tf.TensorType
# Max supported schema versions, with the permitted features checked below.
_VERSIONS = {
    Op.CONV_2D: 3, Op.DEPTHWISE_CONV_2D: 3, Op.AVERAGE_POOL_2D: 2,
    Op.RESHAPE: 1, Op.FULLY_CONNECTED: 12, Op.SOFTMAX: 2,
}
_NAMES = {v: k for k, v in vars(Op).items() if isinstance(v, int)}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _options(node, options):
    table = node.BuiltinOptions()
    _require(node.BuiltinOptionsType() == getattr(tf.BuiltinOptions, options.__name__)
             and table is not None, f'expected {options.__name__}')
    result = options()
    result.Init(table.Bytes, table.Pos)
    return result


def _scales(tensor, index, channels, axis):
    q = tensor.Quantization()
    _require(q is not None and q.ScaleLength() in (1, channels)
             and q.ZeroPointLength() == q.ScaleLength(),
             f't{index}: expected 1 or {channels} scales and matching zero points')
    _require(q.ScaleLength() == 1 or q.QuantizedDimension() == axis,
             f't{index}: quantization axis {q.QuantizedDimension()}, expected {axis}')
    _require(not np.any(q.ZeroPointAsNumpy()), f't{index}: expected symmetric zero points')
    scales = q.ScaleAsNumpy().astype(np.float64)
    _require(np.all(np.isfinite(scales) & (scales > 0)),
             f't{index}: invalid weight or bias scale')
    return np.broadcast_to(scales, (channels,))


class _Reader:
    def __init__(self, data):
        _require(len(data) >= 12 and tf.Model.ModelBufferHasIdentifier(data, 0),
                 'expected a TFL3 FlatBuffer')
        self.model = tf.Model.GetRootAsModel(data, 0)
        _require(self.model.Version() == 3 and self.model.SubgraphsLength() == 1,
                 'expected schema version 3 and exactly one subgraph')
        self.graph = self.model.Subgraphs(0)
        _require(self.graph.InputsLength() == self.graph.OutputsLength() == 1,
                 'expected one input and one output')
        self.tensors = {}
        self.layers = []
        self.underflow = 0

    def tensor(self, index):
        _require(0 <= index < self.graph.TensorsLength(), f'invalid tensor index {index}')
        t = self.graph.Tensors(index)
        _require(not t.IsVariable() and t.Sparsity() is None, f't{index}: expected a dense, fixed tensor')
        _require(0 < t.ShapeLength() <= 4, f't{index}: unexpected tensor rank {t.ShapeLength()}')
        shape = tuple(map(int, t.ShapeAsNumpy()))
        _require(min(shape) > 0, f't{index}: expected positive dimensions, got {shape}')
        _require(t.Buffer() < self.model.BuffersLength(), f't{index}: invalid buffer index {t.Buffer()}')
        buf = self.model.Buffers(t.Buffer())
        _require(not (buf.Offset() or buf.Size()), f't{index}: external buffers are unsupported')
        return t, shape, buf

    def activation(self, index):
        t, shape, buf = self.tensor(index)
        _require(len(shape) in (2, 4) and shape[0] == 1,
                 f't{index}: expected batch-one matrix or NHWC tensor, got {shape}')
        _require(not buf.DataLength(), f't{index}: activation contains constant data')
        if t.ShapeSignatureLength():
            sig = tuple(map(int, t.ShapeSignatureAsNumpy()))
            _require(sig in (shape, (-1, *shape[1:])),
                     f't{index}: only the batch signature may vary, got {sig}')
        q = t.Quantization()
        _require(t.Type() == Type.INT8 and q is not None and
                 q.ScaleLength() == q.ZeroPointLength() == 1,
                 f't{index}: expected per-tensor INT8 activation')
        try:
            return shape, Quantization(q.Scale(0), q.ZeroPoint(0))
        except ValueError as exc:
            raise ValueError(f't{index}: {exc}') from exc

    def constant(self, index, code, rank):
        t, shape, buf = self.tensor(index)
        dtype = np.dtype('i1' if code == Type.INT8 else '<i4')
        _require(t.Type() == code and len(shape) == rank,
                 f't{index}: expected rank-{rank} {dtype} constant, got type {t.Type()}, shape {shape}')
        size = prod(shape) * dtype.itemsize
        _require(buf.DataLength() == size,
                 f't{index}: expected {size} constant bytes, got {buf.DataLength()}')
        return t, buf.DataAsNumpy().view(dtype).reshape(shape).copy()

    def append(self, op, output, attrs, params):
        self.layers.append(Layer(op, [self.tail.name], output.name, attrs, params))
        self.tensors[output.name] = self.tail = output

    def weighted(self, node, code, out):
        fc = code == Op.FULLY_CONNECTED
        dw = code == Op.DEPTHWISE_CONV_2D
        wi, bi = node.Inputs(1), node.Inputs(2)
        wt, w = self.constant(wi, Type.INT8, 2 if fc else 4)
        bt, bias = self.constant(bi, Type.INT32, 1)
        iq, oq = self.tail.quantization, out.quantization
        if fc:
            cfg = _options(node, tf.FullyConnectedOptions)
            _require(not (cfg.WeightsFormat() or cfg.FusedActivationFunction() or
                          cfg.KeepNumDims() or cfg.AsymmetricQuantizeInputs()),
                     'expected default fully connected operation with no fused activation')
            if len(self.tail.shape) == 4:
                _require(self.tail.shape[2:] == (1, 1), 'classifier needs a pooled feature vector')
                flat = Tensor(self.tail.name + '_flat', self.tail.shape[:2], iq, 'row-major')
                self.append('Reshape', flat, {}, {})
            _require(out.shape == (1, w.shape[0]) and w.shape[1] == self.tail.shape[1],
                     f'weights {w.shape} incompatible with classifier {self.tail.shape} -> {out.shape}')
            op, attrs = 'Gemm', {'transB': 1}
        else:
            cfg = _options(node, tf.DepthwiseConv2DOptions if dw else tf.Conv2DOptions)
            w = w.transpose(3, 0, 1, 2) if dw else w.transpose(0, 3, 1, 2)
            attrs = self.convolution(cfg, w, out, dw)
            op = 'Conv'
        _require(bias.shape == (len(w),), f't{bi}: expected {len(w)} bias values, got {bias.shape}')
        scales = _scales(wt, wi, len(w), 3 if dw else 0)
        bias_scales = _scales(bt, bi, len(w), 0)
        _require(np.allclose(bias_scales, iq.scale * scales, atol=0, rtol=1e-6),
                 f't{bi}: expected bias scales equal to input scale times weight scales')
        params = _parameters(w, bias, scales, iq, oq)
        self.underflow += int(np.count_nonzero(params['multiplier'] == 1))
        self.append(op, out, attrs, params)

    def convolution(self, cfg, w, out, depthwise):
        src = self.tail.shape
        _require(len(src) == len(out.shape) == 4, 'convolution requires spatial input and output')
        kernel = list(w.shape[2:])
        stride = [cfg.StrideH(), cfg.StrideW()]
        _require(cfg.DilationHFactor() == cfg.DilationWFactor() == 1, 'expected unit dilation')
        activation = cfg.FusedActivationFunction()
        # ReLU at INT8 code -128 is already implemented by saturation.
        _require(activation == tf.ActivationFunctionType.NONE or
                 (activation == tf.ActivationFunctionType.RELU and out.quantization.zero_point == -128),
                 f'unsupported fused activation {activation} at output zero point {out.quantization.zero_point}')
        if depthwise:
            _require(kernel == [3, 3] and cfg.DepthMultiplier() == 1 and src[1] == len(w),
                     f'expected 3x3 depthwise convolution, multiplier 1, {src[1]} channels')
        elif len(self.layers) > 1:
            _require(kernel == [1, 1] and stride == [1, 1],
                     f'internal ordinary convolution requires 1x1 stride 1, got {kernel}, {stride}')
        _require(stride in ([1, 1], [2, 2]), f'expected equal stride 1 or 2, got {stride}')
        _require(w.shape[1] == (1 if depthwise else src[1]), 'weight/input channel count mismatch')
        _require(cfg.Padding() in (tf.Padding.SAME, tf.Padding.VALID), 'unknown padding mode')
        sizes, pad = [], []
        for n, k, s in zip(src[2:], kernel, stride):
            size = (n + s - 1) // s if cfg.Padding() == tf.Padding.SAME else (n - k) // s + 1
            sizes.append(size)
            pad.append(max(0, (size - 1) * s + k - n))
        _require(out.shape == (1, len(w), *sizes),
                 f'output shape {out.shape} differs from expected {(1, len(w), *sizes)}')
        pads = [v // 2 for v in pad] + [(v + 1) // 2 for v in pad]
        return dict(kernel_shape=kernel, strides=stride, pads=pads,
                    dilations=[1, 1], group=src[1] if depthwise else 1)

    def reshape(self, node, out):
        _require(self.tail.shape[2:] == (1, 1) and out.shape == self.tail.shape[:2] and
                 self.tail.quantization == out.quantization, 'reshape must flatten a 1x1 feature vector')
        if node.InputsLength() == 2:
            _, shape = self.constant(node.Inputs(1), Type.INT32, 1)
        else:
            cfg = _options(node, tf.ReshapeOptions)
            _require(cfg.NewShapeLength() == 2, 'expected a matrix reshape')
            shape = cfg.NewShapeAsNumpy()
        _require(tuple(shape) in (out.shape, (-1, out.shape[1]), (1, -1)),
                 f'reshape values {tuple(shape)} incompatible with {out.shape}')
        self.append('Reshape', out, {}, {})

    def layer(self, node, code, out):
        if code in (Op.CONV_2D, Op.DEPTHWISE_CONV_2D, Op.FULLY_CONNECTED):
            self.weighted(node, code, out)
        elif code == Op.RESHAPE:
            self.reshape(node, out)
        elif code == Op.AVERAGE_POOL_2D:
            cfg = _options(node, tf.Pool2DOptions)
            kernel = [cfg.FilterHeight(), cfg.FilterWidth()]
            strides = [cfg.StrideH(), cfg.StrideW()]
            _require(self.tail.quantization == out.quantization and cfg.Padding() == tf.Padding.VALID
                     and min(strides) > 0 and not cfg.FusedActivationFunction()
                     and tuple(kernel) == self.tail.shape[2:] and out.shape == (*self.tail.shape[:2], 1, 1),
                     f'expected unpadded global average pooling over {self.tail.shape[2:]}')
            self.append('AveragePool', out, dict(kernel_shape=kernel, strides=strides, pads=[0]*4), {})

    def read(self, data):
        g = self.graph
        previous = g.Inputs(0)
        shape, quant = self.activation(previous)
        _require(len(shape) == 4, f't{previous}: expecting a 4D NHWC classifier input')
        name = f't{previous}'
        self.tensors[name] = self.tail = Tensor(name, shape, quant, 'NHWC')
        n, h, w, c = shape
        self.append('Transpose', Tensor(name + '_nchw', (n, c, h, w), quant, 'NCHW'),
                    {'perm': [0, 3, 1, 2]}, {})
        for i in range(g.OperatorsLength()):
            node = g.Operators(i)
            _require(node.OpcodeIndex() < self.model.OperatorCodesLength(), f'operator {i}: invalid opcode index')
            opcode = self.model.OperatorCodes(node.OpcodeIndex())
            code = opcode.BuiltinCode()
            index = node.Outputs(0) if node.OutputsLength() == 1 else None
            try:
                _require(code in _VERSIONS, f'unsupported operator code {code}')
                _require(0 < opcode.Version() <= _VERSIONS[code],
                         f'version {opcode.Version()}, expected 1–{_VERSIONS[code]}')
                _require(i or code == Op.CONV_2D, 'expected an ordinary input convolution')
                _require(code != Op.FULLY_CONNECTED or i == g.OperatorsLength()-2,
                         'only a single classifier directly before Softmax is supported')
                arity = (3,) if code in (Op.CONV_2D, Op.DEPTHWISE_CONV_2D, Op.FULLY_CONNECTED) else (
                    (1, 2) if code == Op.RESHAPE else (1,))
                _require(index is not None and node.InputsLength() in arity and node.Inputs(0) == previous,
                         f'expected sequential input t{previous}, {arity} inputs and one output')
                _require(f't{index}' not in self.tensors, 'tensor written twice')
                shape, q = self.activation(index)
                if code == Op.SOFTMAX:
                    _require(index == g.Outputs(0) and i == g.OperatorsLength()-1 and
                             self.layers[-1].op == 'Gemm' and shape == self.tail.shape and shape[1] >= 2 and
                             _options(node, tf.SoftmaxOptions).Beta() == 1.0 and q == Quantization(1/256, -128),
                             'expected final classifier Softmax with beta=1, scale=1/256 and zero point -128')
                    break
                if len(shape) == 4:
                    n, h, w, c = shape
                    out = Tensor(f't{index}', (n, c, h, w), q, 'NCHW')
                else:
                    out = Tensor(f't{index}', shape, q, 'row-major')
                self.layer(node, code, out)
                previous = index
            except ValueError as exc:
                raise ValueError(f'operator {i} {_NAMES.get(code, code)} -> t{index}: {exc}') from exc
        else:
            raise ValueError('missing terminal Softmax')
        return Program(self.tensors, self.layers, [name], [self.tail.name], {},
                       dict(target='software-v2', numerics=2, source_format='TFLite INT8',
                            source_sha256=sha256(data).hexdigest(), underflow_channels=self.underflow,
                            output='logits', classes=self.tail.shape[1]))


def import_model(path):
    """Load a supported file by its graph semantics. The hash records provenance only."""
    data = Path(path).read_bytes()
    try:
        return _Reader(data).read(data)
    except (IndexError, OverflowError, struct.error, TypeError) as exc:
        raise ValueError(f'invalid TFLite FlatBuffer: {exc}') from exc
