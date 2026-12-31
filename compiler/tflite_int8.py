"""Import the two pinned MLCommons INT8 classifiers into the v2 integer VM.

The published weights, bias and activation scales are used directly. Requantization
uses Ushqyn's single rounding, which can differ from LiteRT's double rounding.
The caller supplies NHWC codes. The last VM tensor contains pre-Softmax logits.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

from quantization import I32_MAX, Quantization, multiplier_shift
from static_pipeline import Layer, Program, Tensor


def _coefficient(ratio):
    # For a shift above 62 even the magnitude of INT32_MIN times the
    # ratio is below 1/2. Use a legal nonzero multiplier with the same
    # all-zero rounded output over the entire INT32 domain.
    if 0 < ratio < 2.0**-32:
        return 1, 62
    return multiplier_shift(ratio)


def _parameters(weight, bias, scales, iq, oq):
    w = np.ascontiguousarray(weight)
    flat = w.reshape(len(w), -1).astype(np.int64)
    if bias.shape != (len(w),) or scales.shape != (len(w),):
        raise ValueError('invalid per-channel bias or scale count')
    sums = np.abs(flat).sum(axis=1)
    corrected = bias.astype(np.int64) - iq.zero_point * flat.sum(axis=1)
    raw_bound = 128 * sums + np.abs(corrected)
    centered_bound = max(128 + iq.zero_point, 127 - iq.zero_point) * sums + np.abs(bias.astype(np.int64))
    if np.any(np.maximum(raw_bound, centered_bound) > I32_MAX):
        raise ValueError('INT32 accumulator overflow is possible')
    pairs = [_coefficient(iq.scale * s / oq.scale) for s in scales]
    return dict(weight=w, bias=bias, corrected_bias=corrected.astype('<i4'),
                weight_scales=scales.copy(),
                multiplier=np.array([m for m, _ in pairs], dtype='<i4'),
                shift=np.array([s for _, s in pairs], dtype=np.int8))


def _verify(data):
    # These models have a narrow graph contract. Do not silently lower a new
    # model revision with unreviewed quantizer or operator semantics.
    digest = hashlib.sha256(data).hexdigest()
    manifests = Path(__file__).resolve().parents[1]/'benchmarks'/'manifests'
    for model in ('kws', 'vww'):
        record = json.loads((manifests/f'{model}.inventory.json').read_text())
        if record['sha256'] == digest:
            return model, digest
    raise ValueError('expected the pinned MLCommons KWS or VWW INT8 model')


def load(path):
    """Load one hash-verified .tflite file and return a static_pipeline.Program."""
    import tflite

    data = Path(path).read_bytes()
    model_name, digest = _verify(data)
    model = tflite.Model.GetRootAsModel(data, 0)
    graph = model.Subgraphs(0)
    op = tflite.BuiltinOperator

    def quant(index):
        t = graph.Tensors(index)
        q = t.Quantization()
        if t.Type() != tflite.TensorType.INT8 or q.ScaleLength() != 1 or q.ZeroPointLength() != 1:
            raise ValueError('expected a per-tensor INT8 activation')
        return Quantization(q.Scale(0), q.ZeroPoint(0))

    def shape(index):
        return tuple(map(int, graph.Tensors(index).ShapeAsNumpy()))

    def constant(index, dtype, code):
        t = graph.Tensors(index)
        if t.Type() != code:
            raise ValueError('constant type mismatch')
        return model.Buffers(t.Buffer()).DataAsNumpy().view(dtype).reshape(shape(index)).copy()

    def options(node, cls):
        table = node.BuiltinOptions()
        attr = cls()
        attr.Init(table.Bytes, table.Pos)
        return attr

    def nchw(index):
        n, h, w, c = shape(index)
        return (n, c, h, w)

    prev = graph.Inputs(0)
    start = f't{prev}'
    name = start + '_nchw'
    tensors = {start: Tensor(start, shape(prev), quant(prev), 'NHWC'),
               name: Tensor(name, nchw(prev), quant(prev), 'NCHW')}
    layers = [Layer('Transpose', [start], name, {'perm': [0, 3, 1, 2]}, {})]
    zero_channels = 0
    for i in range(graph.OperatorsLength()):
        node = graph.Operators(i)
        code = model.OperatorCodes(node.OpcodeIndex()).BuiltinCode()
        if node.Inputs(0) != prev or node.OutputsLength() != 1:
            raise ValueError('expected a linear graph')
        idx = node.Outputs(0)
        iq, oq = quant(prev), quant(idx)
        if code == op.SOFTMAX:
            if (idx != graph.Outputs(0) or i != graph.OperatorsLength()-1 or
                    options(node, tflite.SoftmaxOptions).Beta() != 1.0 or
                    oq != Quantization(1/256, -128)):
                raise ValueError('unexpected Softmax boundary')
            break
        attrs, params = {}, {}
        if code in (op.CONV_2D, op.DEPTHWISE_CONV_2D, op.FULLY_CONNECTED):
            depth = code == op.DEPTHWISE_CONV_2D
            wi, bi = node.Inputs(1), node.Inputs(2)
            w = constant(wi, 'i1', tflite.TensorType.INT8)
            b = constant(bi, '<i4', tflite.TensorType.INT32)
            wq, bq = (graph.Tensors(j).Quantization() for j in (wi, bi))
            if (wq.QuantizedDimension() != (3 if depth else 0) or
                    np.any(wq.ZeroPointAsNumpy()) or np.any(bq.ZeroPointAsNumpy())):
                raise ValueError('expected symmetric channel weights and bias')
            if code == op.FULLY_CONNECTED:
                kind = 'Gemm'
                config = options(node, tflite.FullyConnectedOptions)
                if config.FusedActivationFunction() or config.WeightsFormat() or w.shape[1] != shape(prev)[1]:
                    raise ValueError('unsupported classifier')
                attrs = {'transB': 1}
            else:
                kind = 'Conv'
                cfg = options(node, tflite.DepthwiseConv2DOptions if depth else tflite.Conv2DOptions)
                if (cfg.Padding() != tflite.Padding.SAME or
                        cfg.FusedActivationFunction() != tflite.ActivationFunctionType.RELU or
                        oq.zero_point != -128 or cfg.DilationHFactor() != 1 or cfg.DilationWFactor() != 1):
                    raise ValueError('unsupported convolution or fused activation')
                # RELU at code -128 is already part of the INT8 saturation.
                w = w.transpose(3, 0, 1, 2) if depth else w.transpose(0, 3, 1, 2)
                kernel = list(w.shape[2:])
                strides = [cfg.StrideH(), cfg.StrideW()]
                padding = [max(0, (out-1)*s+k-inp) for inp, out, s, k in
                           zip(nchw(prev)[2:], nchw(idx)[2:], strides, kernel)]
                pads = [p//2 for p in padding] + [(p+1)//2 for p in padding]
                attrs = dict(kernel_shape=kernel, strides=strides, pads=pads, dilations=[1, 1],
                             group=nchw(prev)[1] if depth else 1)
            scales = np.broadcast_to(wq.ScaleAsNumpy().astype(np.float64), (len(w),))
            if not np.allclose(bq.ScaleAsNumpy(), iq.scale*scales, atol=0, rtol=1e-6):
                raise ValueError('bias scale differs from product scale')
            params = _parameters(w, b, scales, iq, oq)
            zero_channels += int(np.count_nonzero(params['multiplier'] == 1))
        elif code == op.AVERAGE_POOL_2D:
            cfg = options(node, tflite.Pool2DOptions)
            kernel = [cfg.FilterHeight(), cfg.FilterWidth()]
            if (iq != oq or cfg.Padding() != tflite.Padding.VALID or cfg.FusedActivationFunction()
                    or tuple(kernel) != nchw(prev)[2:]):
                raise ValueError('expected unpadded global average pooling')
            kind = 'AveragePool'
            attrs = dict(kernel_shape=kernel, strides=[cfg.StrideH(), cfg.StrideW()], pads=[0]*4)
        elif code == op.RESHAPE:
            if iq != oq or nchw(prev)[2:] != (1, 1) or shape(idx) != nchw(prev)[:2]:
                raise ValueError('expected scalar spatial dimensions before flattening')
            kind = 'Reshape'
        else:
            raise ValueError(f'unsupported TFLite opcode {code}')
        out = f't{idx}'
        spatial = len(shape(idx)) == 4
        tensors[out] = Tensor(out, nchw(idx) if spatial else shape(idx), oq,
                              'NCHW' if spatial else 'row-major')
        layers.append(Layer(kind, [name], out, attrs, params))
        prev, name = idx, out
    else:
        raise ValueError('missing terminal Softmax')
    return Program(tensors, layers, [start], [name], {},
                   dict(target='software-v2', numerics=2, model=model_name,
                        source_sha256=digest, source_format='TFLite INT8',
                        underflow_channels=zero_channels, output='logits'))
