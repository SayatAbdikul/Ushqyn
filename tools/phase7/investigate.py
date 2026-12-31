"""Trace full-split VWW argmax differences in the TensorFlow 2.16.2 environment.

A second in-memory model adds operator results to the output list. This avoids
the change in CPU delegates caused by experimental_preserve_all_tensors. The
normal interpreter remains the source of the comparison. Never overwrite a
model, prediction archive, or TFLite comparison report.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import tensorflow as tf
from tensorflow.lite.tools import flatbuffer_utils

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.softmax import softmax, table_bytes

MANIFESTS = ROOT/'benchmarks/manifests'


def sha(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def check(cond, why):
    if not cond:
        raise ValueError(why)


def inputs(path, name, scale, zero):
    """Stream uncompressed samples without holding the 1.2 GB array in RAM."""
    with zipfile.ZipFile(path) as dataset, dataset.open(name+'.npy') as f:
        check(np.lib.format.read_magic(f) == (1, 0), 'unexpected NPZ header')
        shape, column_major, dtype = np.lib.format.read_array_header_1_0(f)
        check(shape[1:] == (1,96,96,3) and not column_major and dtype == np.float32,
              'expected FP32 NHWC images')
        for _ in range(shape[0]):
            x = np.frombuffer(f.read(96*96*3*4), dtype).reshape(shape[1:])
            scaled = np.asarray(x/scale, np.float64)
            yield np.clip(np.copysign(np.floor(abs(scaled)+.5),scaled)+zero,-128,127).astype(np.int8)


def dot(x, weight, bias, node, shape):
    """Raw centered input by original TFLite filter, with INT64 intermediates."""
    if node['op'] == 'FULLY_CONNECTED':
        return x @ weight.T + bias
    attr = node['attributes']['fields']
    sy, sx = attr['StrideH'], attr['StrideW']
    _, h, w, _ = shape
    kh, kw = weight.shape[1:3]
    py = max(0, (h-1)*sy+kh-x.shape[1])
    px = max(0, (w-1)*sx+kw-x.shape[2])
    padded = np.pad(x, ((0,0),(py//2,py-py//2),(px//2,px-px//2),(0,0)))
    win = np.lib.stride_tricks.sliding_window_view(padded,(kh,kw),axis=(1,2))[:,::sy,::sx]
    if node['op'] == 'CONV_2D':
        return np.einsum('nyxcrs,orsc->nyxo',win,weight)+bias
    check(node['op'] == 'DEPTHWISE_CONV_2D','unexpected opcode')
    return np.einsum('nyxcrs,rsc->nyxc',win,weight[0])+bias


def replay(model, inventory, x, *, fp32=False, witness=None, change=None):
    """Compare v2 single rounding with a separate floating point hypothesis."""
    tensors = inventory['tensors']
    graph = model.subgraphs[0]

    def constant(i, dtype):
        buf = model.buffers[graph.tensors[i].buffer].data
        return np.frombuffer(buf,dtype).reshape(tensors[i]['shape']).astype(np.int64)

    values = {0:x}
    for node in inventory['operators']:
        i = node['inputs'][0]
        j, = node['outputs']
        shape = tensors[j]['shape']
        q, out = (tensors[t]['quantization'] for t in (i,j))
        scale, zero = q['scales'][0], q['zero_points'][0]
        target, offset = out['scales'][0], out['zero_points'][0]
        inp = values[i]
        if node['op'] == 'SOFTMAX':
            probs = softmax(inp.tobytes(), table_bytes(scale))
            values[j] = np.frombuffer(probs,np.int8).reshape(shape)
        elif node['op'] == 'RESHAPE':
            values[j] = inp.reshape(shape)
        elif node['op'] == 'AVERAGE_POOL_2D':
            n = inp.shape[1]*inp.shape[2]
            values[j] = ((inp.sum((1,2),keepdims=True)+n//2)//n).astype(np.int8)
        else:
            _, wi, bi = node['inputs']
            acc = dot(inp.astype(np.int64)-zero, constant(wi,'i1'), constant(bi,'<i4'),node,shape)
            ws = np.asarray(tensors[wi]['quantization']['scales'],np.float64)
            ratio = ws*scale/target
            mantissa, exp = np.frexp(ratio)
            m = np.floor(mantissa*(1 << 31)+.5).astype(np.int64)
            s = 31-exp.astype(np.int64)
            # Tiny ratios cannot reach 0.5 anywhere on the INT32 domain.
            m, s = np.where(s>62,1,m), np.minimum(s,62)
            prod = acc*m
            magnitude = (abs(prod)+(np.int64(1) << (s-1))) >> s
            fixed = np.where(prod < 0, -magnitude, magnitude)
            # This is a testable numerical alternative, not a claim about
            # which CPU instruction or kernel TensorFlow Lite selected.
            factor = ws.astype(np.float32)*np.float32(scale)/np.float32(target)
            scaled = acc.astype(np.float32)*factor
            nearest = np.rint(scaled).astype(np.int64)
            values[j] = np.clip((nearest if fp32 else fixed)+offset,-128,127).astype(np.int8)
            if change and j == change['tensor']:
                pos = tuple(change['coordinate'])
                check(int(values[j][pos]) == change['phase7_code'], 'intervention site changed')
                values[j][pos] = change['tflite_code']
            if witness is not None and not witness.get('example'):
                ref = witness['actual'][j]
                unequal = np.argwhere(ref != values[j])
                if len(unequal):
                    pos = tuple(unequal[0].tolist())
                    c = pos[-1] if len(m)>1 else 0
                    witness['example'] = dict(operator_index=node['index'], operator=node['op'],
                        tensor=j, coordinate=list(pos), unequal_codes=len(unequal),
                        accumulator=int(acc[pos]), multiplier=int(m[c]), shift=int(s[c]),
                        fixed_product_over_denominator=int(prod[pos])/2**int(s[c]),
                        fp32_scaled=float(scaled[pos]), output_zero_point=offset,
                        phase7_code=int(values[j][pos]), tflite_code=int(ref[pos]),
                        fp32_nearest_even_code=int(np.clip(nearest[pos]+offset,-128,127)))
    return values


def vectors(scores, probs, label):
    top = int(probs.argmax())
    return dict(logits=scores.flatten().tolist(), probabilities=probs.flatten().tolist(),
                logits_tie=bool(scores.min()==scores.max()), probability_tie=bool(probs.min()==probs.max()),
                argmax=top, correct=bool(top==label))


def investigate(path, split, quality):
    meta = json.loads((quality/'vww.json').read_bytes())
    baseline = json.loads((quality/'vww.tflite.json').read_bytes())
    predictions = quality/'vww.predictions.npz'
    data = json.loads((MANIFESTS/'vww.data.json').read_bytes())
    inventory = json.loads((MANIFESTS/'vww.inventory.json').read_bytes())
    check(tf.__version__ == baseline['tensorflow'] and sha(path) == inventory['sha256'] ==
          meta['source_sha256'] == baseline['model_sha256'], 'interpreter or model mismatch')
    check(sha(quality/'vww.json') == baseline['quality_sha256'] and
          sha(predictions) == meta['predictions_sha256'] and sha(split) == meta['npz_sha256']
          and sha(MANIFESTS/'vww.data.json') == meta['manifest_sha256'], 'data mismatch')
    with np.load(predictions,allow_pickle=False) as pred, np.load(split,allow_pickle=False) as ds:
        probs, scores = pred['probabilities'], pred['logits']
        labels, ids = pred['labels'], pred['sample_ids']
        np.testing.assert_array_equal(ds['sample_ids'],ids)
        np.testing.assert_array_equal(ds['labels'],labels)
    normal = tf.lite.Interpreter(model_path=str(path),num_threads=1)
    model = flatbuffer_utils.read_model(str(path))
    graph = model.subgraphs[0]
    outputs = [int(op.outputs[0]) for op in graph.operators]
    graph.outputs = np.array([outputs[-1]]+outputs[:-1],np.int32)
    extended = bytes(flatbuffer_utils.convert_object_to_bytearray(model))
    probe = tf.lite.Interpreter(model_content=extended,num_threads=1)
    for runner in (normal,probe):
        runner.allocate_tensors()
    src, = normal.get_input_details()
    dst, = normal.get_output_details()
    def delegates(runner):
        return [op['outputs'].tolist() for op in runner._get_ops_details() if op['op_name']=='DELEGATE']
    original_groups, probe_groups = delegates(normal), delegates(probe)
    check(original_groups and len(probe_groups)==len(original_groups),'delegate configuration changed')
    actual = np.empty_like(probs)
    h = hashlib.sha256()
    cases = []
    for index, x in enumerate(inputs(split,data['input_name'],*src['quantization'])):
        h.update(x.tobytes())
        normal.set_tensor(src['index'],x)
        normal.invoke()
        actual[index] = normal.get_tensor(dst['index'])[0]
        if probs[index].argmax() == actual[index].argmax():
            continue
        probe.set_tensor(src['index'],x)
        probe.invoke()
        exposed = {i:probe.get_tensor(i) for i in outputs}
        np.testing.assert_array_equal(exposed[outputs[-1]][0],actual[index])
        witness = {'actual':exposed}
        local = replay(model,inventory,x,witness=witness)
        shadow = replay(model,inventory,x,fp32=True)
        first = witness['example']
        corrected = replay(model,inventory,x,change=first)
        np.testing.assert_array_equal(local[outputs[-1]][0],probs[index])
        np.testing.assert_array_equal(local[outputs[-2]][0],scores[index])
        layers = []
        for node in inventory['operators']:
            j, = node['outputs']
            diff = np.abs(local[j].astype(np.int16)-exposed[j])
            layers.append(dict(tensor=j, unequal=int(np.count_nonzero(diff)), max_abs=int(diff.max()),
                               fp32_unequal=int(np.count_nonzero(shadow[j]!=exposed[j]))))
        label = int(labels[index])
        cases.append(dict(index=index, sample=str(ids[index]), truth=label,
                     input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                     phase7=vectors(scores[index],probs[index],label),
                     tflite=vectors(exposed[outputs[-2]],actual[index],label),
                     fp32_test=vectors(shadow[outputs[-2]],shadow[outputs[-1]],label),
                     one_code_test=vectors(corrected[outputs[-2]],corrected[outputs[-1]],label),
                     first_difference=first, layers=layers))
        print(index, cases[-1]['first_difference'], 'fp32 differences',
              [(d['tensor'],d['fp32_unequal']) for d in layers if d['fp32_unequal']], flush=True)
    check(h.hexdigest()==meta['inputs_sha256']==baseline['input_sha256'],'different input byte stream')
    delta = abs(actual.astype(np.int16)-probs)
    totals = dict(population=index+1, tflite_correct=int((actual.argmax(1)==labels).sum()),
                  phase7_correct=int((probs.argmax(1)==labels).sum()), max_code_error=int(delta.max()),
                  unequal_vectors=int(np.count_nonzero(delta.max(1))), argmax_disagreements=len(cases))
    check(all(baseline[k]==v for k,v in totals.items()),'full-split comparison changed')
    checks = dict(
        tied_decisions=sum(c['phase7']['probability_tie'] or c['tflite']['probability_tie'] for c in cases),
        first_one_code_differences=sum(c['first_difference']['unequal_codes']==1 and
            abs(c['first_difference']['phase7_code']-c['first_difference']['tflite_code'])==1 for c in cases),
        fp32_matching_tensors=sum(l['fp32_unequal']==0 for c in cases for l in c['layers']),
        traced_tensors=sum(len(c['layers']) for c in cases),
        one_code_tflite_matches=sum(c['one_code_test']==c['tflite'] for c in cases))
    return dict(model_sha256=sha(path),tensorflow=tf.__version__,input_sha256=h.hexdigest(),
                split=meta['split'],comparison_sha256=sha(quality/'vww.tflite.json'),
                script_sha256=sha(Path(__file__)), trace_model_sha256=hashlib.sha256(extended).hexdigest(),
                delegated_output_groups=original_groups, trace_delegated_output_groups=probe_groups,
                method='Use unmodified TFLite outputs for full-split selection. Expose intermediate '
                'outputs only on an in-memory copy. Check the trace final vector against the original. '
                'Check integer replay against saved Phase 7 logits and probabilities. Indices start at '
                'zero. First index wins ties. The FP32 test changes only the weighted requantizers '
                'to a binary32 scale, multiplication and nearest-even rounding. The one-code test '
                'replaces only the first differing activation byte with its TFLite value, then '
                'continues with the original Phase 7 arithmetic.',
                interpretation='The first fixed-point results lie just above a half-integer. '
                'Binary32 produces exact halves. Nearest-even rounding at these halves picks the '
                'lower integer. This explains the observed differences at the first affected '
                'activations. The comparison does not identify a specific delegate kernel.',
                checks=checks,
                physical_board=False, official_benchmark_certified=False, **totals, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz-dir',type=Path,default=ROOT/'work/quality')
    parser.add_argument('--quality',type=Path,default=ROOT/'work/phase7/quality')
    args = parser.parse_args()
    spec = json.loads((MANIFESTS/'vww.json').read_bytes())
    model, = [entry for entry in spec['files'] if entry['path'].endswith('/vww_96_int8.tflite')]
    result = investigate(ROOT/'work/upstream'/model['path'],args.npz_dir/'vww.accuracy.npz',args.quality)
    (args.quality/'vww.differences.json').write_text(json.dumps(result,indent=2)+'\n')
