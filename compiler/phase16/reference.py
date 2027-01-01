"""Independent integer calculations on logical tensors before any scheduling.

Use centered input codes, unmodified bias and the original scales. Never use
packed coefficients, transformed tiles, memory placement or predicted timing.
"""
from decimal import Decimal, localcontext
from functools import lru_cache
from hashlib import sha256

import numpy as np


def _rescale(acc, ratios, zero):
    # Reconstruct Q31 with integer division. The output channel is axis 1.
    ratios = np.atleast_1d(np.asarray(ratios, dtype=np.float64))
    frac, exp = np.frexp(ratios)
    m = np.floor(frac * 2**31 + 0.5).astype(np.int64)
    carry = m == 2**31
    m[carry] //= 2
    shift = 31 - exp.astype(np.int64) - carry
    # Ratios below 2^-32 round every representable accumulator to zero.
    tiny = ratios < 2.0**-32
    m[tiny], shift[tiny] = 0, 0
    shape = (1, len(m)) + (1,) * (acc.ndim-2)
    prod = acc * m.reshape(shape)
    denom = (np.int64(1) << shift).reshape(shape)
    q, r = np.divmod(np.abs(prod), denom)
    q += 2*r >= denom
    return (np.where(prod < 0, -q, q) + zero).clip(-128, 127).astype(np.int8)


def _convolve(x, w, attrs):
    pt, pl, pb, pr = attrs['pads']
    sh, sw = attrs['strides']
    if pt or pl or pb or pr:
        x = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
    # Operate on logical pixel neighborhoods with centered-zero padding.
    windows = np.lib.stride_tricks.sliding_window_view(x, w.shape[2:], axis=(2, 3))
    windows = windows[:, :, ::sh, ::sw]
    if attrs['group'] == 1:
        return np.einsum('nchwij,ocij->nohw', windows, w)
    return np.einsum('nchwij,cij->nchw', windows, w[:, 0])


def _evaluate(graph, x, retain):
    values = {graph.inputs[0]: x}
    for layer in graph.layers:
        src = graph.tensors[layer.inputs[0]]
        dst = graph.tensors[layer.output]
        iq, oq = src.quantization, dst.quantization
        if layer.op == 'Transpose':
            y = x.transpose(layer.attributes['perm'])
        elif layer.op == 'Reshape':
            y = x.reshape(len(x), *dst.shape[1:])
        else:
            centered = x.astype(np.int64) - iq.zero_point
            if layer.op == 'AveragePool':
                count = x.shape[2] * x.shape[3]
                acc = centered.sum(axis=(2, 3), keepdims=True)
                ratios = iq.scale / (count * oq.scale)
            elif layer.op in ('Conv', 'Gemm'):
                params = layer.parameters
                w = params['weight'].astype(np.int64)
                acc = (_convolve(centered, w, layer.attributes) if layer.op == 'Conv'
                       else centered @ w.T)
                acc += params['bias'].reshape((1, -1) + (1,) * (acc.ndim - 2))
                ratios = iq.scale * params['weight_scales'] / oq.scale
            else:
                raise ValueError(f'unsupported integer reference operation {layer.op}')
            if np.any(acc < -2**31) or np.any(acc >= 2**31):
                raise ValueError(f'{layer.output}: reference accumulator outside INT32')
            y = _rescale(acc, ratios, oq.zero_point)
        if y.shape != (len(x), *dst.shape[1:]):
            raise ValueError(f'{layer.output}: calculated {y.shape} differs from graph {dst.shape}')
        if retain:
            values[layer.output] = y
        x = y
    return values if retain else x


def reference(graph, x):
    """Return every logical activation for one NHWC INT8 input or input byte string."""
    shape = graph.tensors[graph.inputs[0]].shape
    arr = np.frombuffer(x, dtype=np.int8).reshape(shape) if isinstance(x, bytes) else np.asarray(x)
    if arr.shape != shape or arr.dtype != np.int8:
        raise ValueError(f'expected one INT8 input of shape {shape}, got {arr.dtype} {arr.shape}')
    return _evaluate(graph, arr, True)


def logits_batch(graph, xs):
    """Evaluate independent examples together for software accuracy checks."""
    xs = np.asarray(xs)
    shape = graph.tensors[graph.inputs[0]].shape
    if xs.dtype != np.int8 or xs.ndim != 4 or not len(xs) or xs.shape[1:] != shape[1:]:
        raise ValueError(f'expected an INT8 batch of {shape[1:]} inputs')
    return _evaluate(graph, xs, False)


@lru_cache(maxsize=32)
def _q20_table(scale):
    with localcontext() as ctx:
        ctx.prec = 50
        scale = Decimal.from_float(float(scale))
        return tuple(round((-scale * d).exp() * (1 << 20)) if scale*d < 20 else 0
                     for d in range(256))


def probabilities(graph, logits):
    """Q20 Softmax over only the true classes. Return signed INT8 codes as bytes."""
    tensor = graph.tensors[graph.outputs[0]]
    arr = np.frombuffer(logits, np.int8) if isinstance(logits, bytes) else np.asarray(logits)
    classes = tensor.shape[1]
    if arr.dtype != np.int8 or arr.shape not in ((classes,), (1, classes)):
        raise ValueError(f'expected exactly {classes} signed INT8 scores')
    scores = arr.reshape(-1).tolist()
    peak = max(scores)
    table = _q20_table(tensor.quantization.scale)
    terms = [table[peak - score] for score in scores]
    total = sum(terms)
    return bytes(min(255, (512 * term + total) // (2 * total)) ^ 128 for term in terms)


def residual_pair(channels=12, zero_point=-9):
    """Isolate a residual join after pooling. Both vectors must already be adjacent.

    For two codes with the same scale and zero point z, adding real values
    gives the saturated code a+b-z. A [I I] pointwise kernel performs this
    operation exactly. The identity classifier exposes every result as a score.
    This probe does not establish branch placement or arbitrary residual support.
    """
    from quantization import Quantization
    from static_pipeline import Layer, Program, Tensor

    if not isinstance(channels, int) or channels % 4 or not 4 <= channels <= 64:
        raise ValueError('join requires 4 to 64 channels, divisible by four')
    q = Quantization(1/32, zero_point)
    c = channels
    tensors = {
        'pair': Tensor('pair', (1, 1, 1, 2*c), q, 'NHWC'),
        'vectors': Tensor('vectors', (1, 2*c, 1, 1), q, 'NCHW'),
        'sum': Tensor('sum', (1, c, 1, 1), q, 'NCHW'),
        'flat': Tensor('flat', (1, c), q, 'row-major'),
        'scores': Tensor('scores', (1, c), q, 'row-major'),
    }

    def params(weights, terms):
        return dict(weight=weights, bias=np.zeros(c, '<i4'), weight_scales=np.ones(c),
                    corrected_bias=np.full(c, -terms*zero_point, '<i4'),
                    multiplier=np.full(c, 1 << 30, '<i4'), shift=np.full(c, 30, np.int8))

    eye = np.eye(c, dtype=np.int8)
    joined = np.concatenate((eye, eye), axis=1)[:, :, None, None]
    layers = [
        Layer('Transpose', ['pair'], 'vectors', {'perm': [0, 3, 1, 2]}, {}),
        Layer('Conv', ['vectors'], 'sum', dict(kernel_shape=[1, 1], group=1, strides=[1, 1],
                                              dilations=[1, 1], pads=[0]*4), params(joined, 2)),
        Layer('Reshape', ['sum'], 'flat', {}, {}),
        Layer('Gemm', ['flat'], 'scores', {'transB': 1}, params(eye, 1)),
    ]
    identity = f'residual-pair-v1/{channels}/{zero_point}'.encode()
    return Program(tensors, layers, ['pair'], ['scores'], {},
                   dict(source_format='isolated residual probe',
                        source_sha256=sha256(identity).hexdigest(), classes=c, output='logits'))
