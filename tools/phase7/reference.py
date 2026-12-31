"""Verify imported pre-Softmax tensors against a separate NHWC implementation.

Run after preparing work/upstream and work/phase7/inputs. This reads the
published FlatBuffer constants and the checked-in operator inventories. It
uses the FPGA's rounding policy. The optional --reports directory supplies
TinyNPU's published LiteRT outputs and P7 board records. No external code runs.
"""
import argparse
import csv
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path
import sys
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'compiler'), str(ROOT)]
from integer_reference import evaluate
from tflite_int8 import load
from tools.phase7.softmax import softmax, table_bytes

MANIFESTS = ROOT/'benchmarks/manifests'
WORK = ROOT/'work/phase7'
# https://github.com/lc-may/tiny_npu/tree/10052ef84931581ac69cb9e91b2f5b489ada8de2/evaluation/npu/reports
REPORTS = {
    'npu_u55_public_outputs.csv': 'c68f4f70cbc91c31c508cc4596839ba939bb707dd50e9cbe5e455a6e1c5a15c2',
    'npu_p7_board.csv': '820c368f4008c787b986bed14e18172d42c7e400aee8852daefe19ee26f1aa67',
}


def model_path(model):
    meta = json.loads((MANIFESTS/f'{model}.inventory.json').read_text())
    files = json.loads((MANIFESTS/f'{model}.json').read_text())['files']
    spec, = (entry for entry in files if entry['sha256'] == meta['sha256'])
    return ROOT/'work/upstream'/spec['path']


def _rescale(acc, ratios, offset):
    """Independent Q31 coefficient construction. Python integers cover shifts >62."""
    result = np.empty(acc.shape, dtype=np.int8)
    for channel, ratio in enumerate(np.broadcast_to(ratios, (acc.shape[-1],))):
        frac, exp = math.frexp(ratio)
        mul = math.floor(frac * (1 << 31) + .5)
        den = 1 << (31-exp)
        def code(value):
            product = int(value)*mul
            magnitude = (abs(product)*2 + den) // (2*den)
            centered = -magnitude if product < 0 else magnitude
            return min(127, max(-128, centered + offset))
        result[..., channel] = np.vectorize(code, otypes=[np.int8])(acc[..., channel])
    return result


def _probabilities(logits, scale):
    """Independent high-precision evaluation of the Q20 probability contract."""
    with localcontext() as ctx:
        ctx.prec = 50
        peak = int(logits.max())
        terms = [round((Decimal(int(x)-peak)*Decimal(scale)).exp()*(1 << 20))
                 for x in logits.flat]
    total = sum(terms)
    return np.array([min(255, (512*t+total)//(2*total))-128 for t in terms], np.int8)


def reference(model, path, x):
    """Compute every output in TFLite tensor order without the compiler Program."""
    import tflite
    meta = json.loads((MANIFESTS/f'{model}.inventory.json').read_text())
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta['sha256']:
        raise ValueError('model identity mismatch')
    flat = tflite.Model.GetRootAsModel(raw, 0)
    tensors = meta['tensors']

    def constant(index, dtype):
        buf = flat.Buffers(flat.Subgraphs(0).Tensors(index).Buffer())
        return np.frombuffer(buf.DataAsNumpy(), dtype).reshape(tensors[index]['shape']).astype(np.int64)

    first, = meta['inputs']
    if list(x.shape) != tensors[first]['shape'] or x.dtype != np.int8:
        raise ValueError('expected an NHWC INT8 model input')
    values = {first: x}
    for node in meta['operators']:
        kind = node['op']
        src = node['inputs'][0]
        dst, = node['outputs']
        inp = values[src]
        shape = tensors[dst]['shape']
        iq, oq = (tensors[k]['quantization'] for k in (src, dst))
        centered = inp.astype(np.int64) - iq['zero_points'][0]
        if kind == 'SOFTMAX':
            out = _probabilities(inp, iq['scales'][0]).reshape(shape)
        elif kind == 'RESHAPE':
            out = inp.reshape(shape)
        elif kind == 'AVERAGE_POOL_2D':
            # Both global pools have odd areas. Integer rounding of the
            # signed codes is unambiguous, including negative values.
            count = inp.shape[1]*inp.shape[2]
            out = ((inp.sum(axis=(1, 2), keepdims=True)+count//2)//count).astype(np.int8)
        else:
            _, wi, bi = node['inputs']
            weights, bias = constant(wi, 'i1'), constant(bi, '<i4')
            if kind == 'FULLY_CONNECTED':
                acc = centered @ weights.T + bias
            else:
                fields = node['attributes']['fields']
                sh, sw = fields['StrideH'], fields['StrideW']
                _, h, w, _ = shape
                kh, kw = weights.shape[1:3]
                top = max(0, (h-1)*sh+kh-inp.shape[1])//2
                left = max(0, (w-1)*sw+kw-inp.shape[2])//2
                acc = np.broadcast_to(bias, shape).copy()
                # Iterate over the filter in NHWC order. Each tap contributes
                # only inside the original input. Padding has centered value 0.
                for ky in range(kh):
                    y = np.arange(h)*sh+ky-top
                    ys = np.flatnonzero((y >= 0) & (y < inp.shape[1]))
                    for kx in range(kw):
                        col = np.arange(w)*sw+kx-left
                        xs = np.flatnonzero((col >= 0) & (col < inp.shape[2]))
                        patch = centered[0, y[ys, None], col[xs], :]
                        tap = weights[:, ky, kx]
                        if kind == 'CONV_2D':
                            term = patch @ tap.T
                        elif kind == 'DEPTHWISE_CONV_2D':
                            term = patch * tap[0]
                        else:
                            raise ValueError(kind)
                        acc[0, ys[:, None], xs] += term
            ratios = np.array(tensors[wi]['quantization']['scales'])*iq['scales'][0]/oq['scales'][0]
            out = _rescale(acc, ratios, oq['zero_points'][0])
        values[dst] = out
    return values


def verify(model, path, program, x):
    raw = reference(model, path, x)
    actual = evaluate(program, {program.inputs[0]: x})
    for layer in program.layers:
        if layer.op == 'Transpose':
            expected = x.transpose(0, 3, 1, 2)
        else:
            expected = raw[int(layer.output[1:])]
            if expected.ndim == 4:
                expected = expected.transpose(0, 3, 1, 2)
        np.testing.assert_array_equal(actual[layer.output], expected, err_msg=layer.output)
    name, = program.outputs
    scores = actual[name].tobytes()
    probs = softmax(scores, table_bytes(program.tensors[name].quantization.scale))
    if probs != raw[max(raw)].tobytes():
        raise ValueError('Q20 probability mismatch')
    return dict(input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                expected_tensor_sha256={str(k): hashlib.sha256(v.tobytes()).hexdigest()
                                        for k, v in raw.items()},
                logits=scores.hex(), probabilities=probs.hex(), matched_layers=len(program.layers))


def _reports(folder):
    data = []
    for name, digest in REPORTS.items():
        raw = (folder/name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f'unexpected TinyNPU report: {name}')
        data.append(list(csv.DictReader(raw.decode().splitlines())))
    return data


def compare(model, x, result, records):
    """Identify the right sample by the board's actual packed-input checksum."""
    outputs, trials = records
    if model == 'kws':
        # Tile a 49x10 feature map into 25x6 blocks of four signed bytes.
        padded = np.pad(x[0, :, :, 0], ((0, 1), (1, 1)), constant_values=83)
        packed = padded.reshape(25, 2, 6, 2).transpose(0, 2, 1, 3)
    else:
        packed = np.pad(x, ((0, 0), (0, 0), (0, 0), (0, 1)))
    crc = f'{zlib.crc32(packed.tobytes()):08X}'
    runs = [r for r in trials if r['suite'] == 'p7_'+model and r['case'].endswith('__p7')
            and r['input_crc32'] == crc and r['result'] == 'PASS']
    if len(runs) != (3 if model == 'kws' else 2):
        raise ValueError('incomplete P7 trials or different input')
    sample, = {r['case'].removesuffix('__p7').removeprefix('vww__') for r in runs}
    row, = [r for r in outputs if r['sample'] == sample and
            r['model'] == ('kws_ref_model' if model == 'kws' else 'vww') and
            r['suite'] in ('u55_kws', 'u55_public_classifiers')]
    probs = bytes.fromhex(result['probabilities'])
    target = bytes.fromhex(row['litert_hex'])
    if (hashlib.sha256(target).hexdigest() != row['litert_sha256'] or
            hashlib.sha256(probs.ljust(int(runs[0]['output_bytes']), b'\x80')).hexdigest() != row['raw_sha256']):
        raise ValueError('reference output mismatch')
    if any(f'{zlib.crc32(probs.ljust(int(r["output_bytes"]), bytes([128]))):08X}' != r['crc32'] for r in runs):
        raise ValueError('P7 board checksum mismatch')
    ref = np.frombuffer(target, np.int8)
    actual = np.frombuffer(probs, np.int8)
    return dict(sample=sample, p7_trials=len(runs), p7_input_crc32=crc, p7_output_match=True,
                recorded_litert=target.hex(), max_abs_code_error=int(np.max(abs(actual.astype(int)-ref))),
                same_top1=bool(actual.argmax() == ref.argmax()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=WORK/'inputs')
    parser.add_argument('--reports', type=Path, help='pinned TinyNPU evaluation/npu/reports directory')
    parser.add_argument('--output', type=Path, default=WORK/'reference.json')
    args = parser.parse_args()
    records = _reports(args.reports) if args.reports else None
    rows = []
    for model, count in [('kws', 5), ('vww', 3)]:
        path = model_path(model)
        program = load(path)
        for i in range(count):
            key = f'{model}-{i}'
            x = np.fromfile(args.inputs/f'{key}.bin', np.int8).reshape(program.tensors[program.inputs[0]].shape)
            row = verify(model, path, program, x)
            if records:
                row.update(compare(model, x, row, records))
            rows.append(dict(name=key, model_sha256=program.provenance['source_sha256'], **row))
            print(key, row['matched_layers'], 'layers, scores', row['logits'], 'probabilities', row['probabilities'])
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(reports=REPORTS if records else {}, cases=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
