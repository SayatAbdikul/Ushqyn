#!/usr/bin/env python3
"""Evaluate published KWS and VWW weights with the Phase 7 integer contract.

Read the content-pinned accuracy NPZ files prepared by the upstream MFCC
and image recipes. No calibration or training inputs are needed. Results
measure the software arithmetic on research splits, without a board.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "compiler")]
from tflite_int8 import load
from integer_reference import evaluate
from quantization import multiplier_shift
from tools.phase7.reference import model_path
from tools.phase7.softmax import softmax, table_bytes

MANIFESTS = ROOT / "benchmarks/manifests"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def split(model, path):
    """Check every feature and label against the committed dataset inventory."""
    source = MANIFESTS / f"{model}.data.json"
    meta = json.loads(source.read_text())
    test = meta["splits"]["accuracy"]
    records = test["records"]
    if (sha(path)!=test["npz_sha256"] or len(records)!=test["count"] or
            len(records)!={"kws":4890,"vww":10961}[model]):
        raise ValueError("unexpected accuracy set")
    with np.load(path,allow_pickle=False) as arrays:
        features = arrays[meta["input_name"]]
        labels = arrays["labels"]
        ids = arrays["sample_ids"]
    if (len(features)!=len(records) or len(set(ids))!=len(records) or
            features.dtype!=np.float32 or not np.isfinite(features).all() or
            ids.tolist()!=[r["id"] for r in records] or
            labels.tolist()!=[r["label"] for r in records]):
        raise ValueError("input or label mismatch")
    for x, row in zip(features,records,strict=True):
        if hashlib.sha256(x.tobytes()).hexdigest()!=row["feature_sha256"]:
            raise ValueError(f"preprocessing mismatch at {row['id']}")
    evidence = dict(split=meta["metadata"]["name"],manifest_sha256=sha(source),
                    npz_sha256=test["npz_sha256"],checked_features=len(records))
    return features[:,0], labels, ids, evidence


def rescale(acc, multiplier, shift, zero):
    product = acc.astype(np.int64)*multiplier
    shifts = np.asarray(shift,np.int64)
    offset = np.left_shift(np.int64(1),shifts) >> 1
    magnitude = (np.abs(product)+offset) >> shifts
    return np.clip(np.where(product<0,-magnitude,magnitude)+zero,-128,127).astype(np.int8)


def dot(x, weight):
    # BLAS accelerates the raw integer dot only. Every product and every
    # partial sum is an exactly representable binary32 integer by this bound.
    # Add bias in int64. Floating point never participates in requantization.
    if (128*np.abs(weight.astype(np.int64)).sum(axis=1)).max() >= 2**24:
        raise ValueError("dot exceeds exact binary32 integer bound")
    return (x.astype(np.float32) @ weight.astype(np.float32).T).astype(np.int64)


def batch(program, inputs, check_indices):
    """Evaluate batches in NHWC, checking selected cases against the NCHW oracle."""
    x = inputs
    oracle = {i:evaluate(program,{program.inputs[0]:inputs[i:i+1]}) for i in check_indices}
    for layer in program.layers:
        iq = program.tensors[layer.inputs[0]].quantization
        dest = program.tensors[layer.output]
        oq = dest.quantization
        p, attr = layer.parameters, layer.attributes
        if layer.op=="Transpose":
            if attr["perm"]!=[0,3,1,2]:
                raise ValueError("unexpected layout")
        elif layer.op in ("Conv","Gemm"):
            w = p["weight"]
            if layer.op=="Gemm":
                raw = dot(x,w)
            else:
                kh,kw = attr["kernel_shape"]
                sh,sw = attr["strides"]
                pt,pl,pb,pr = attr["pads"]
                if any((pt,pl,pb,pr)):
                    x = np.pad(x,((0,0),(pt,pb),(pl,pr),(0,0)),constant_values=iq.zero_point)
                if attr["group"]==1:
                    patches = np.lib.stride_tricks.sliding_window_view(x,(kh,kw),axis=(1,2))
                    flat = patches[:,::sh,::sw].reshape(-1,w[0].size)
                    raw = dot(flat,w.reshape(len(w),-1))
                    raw = raw.reshape(len(x),*dest.shape[2:],len(w))
                else:
                    if attr["group"]!=x.shape[3] or len(w)!=x.shape[3] or w.shape[1]!=1:
                        raise ValueError("unexpected depthwise channel layout")
                    raw = np.zeros((len(x),*dest.shape[2:],len(w)),dtype=np.int32)
                    for y in range(kh):
                        for col in range(kw):
                            taps = x[:,y:y+sh*raw.shape[1]:sh,col:col+sw*raw.shape[2]:sw]
                            raw += taps*w[:,0,y,col].astype(np.int32)
            x = rescale(raw+p["corrected_bias"].astype(np.int64),
                        p["multiplier"],p["shift"],oq.zero_point)
        elif layer.op=="AveragePool":
            if tuple(attr["kernel_shape"])!=x.shape[1:3] or any(attr["pads"]):
                raise ValueError("expected global average pool")
            m,s = multiplier_shift(iq.scale/(oq.scale*x.shape[1]*x.shape[2]))
            sums = (x.astype(np.int32)-iq.zero_point).sum(axis=(1,2),keepdims=True)
            x = rescale(sums,m,s,oq.zero_point)
        elif layer.op=="Reshape":
            x = x.reshape(len(x),-1)
        else:
            raise ValueError(layer.op)
        for i, expected in oracle.items():
            output = x[i:i+1]
            if output.ndim==4:
                output = output.transpose(0,3,1,2)
            np.testing.assert_array_equal(output,expected[layer.output],err_msg=layer.output)
    return x


def run(model, folder, output, batch_size=32):
    program = load(model_path(model))
    features, labels, ids, evidence = split(model,folder/f"{model}.accuracy.npz")
    tensor = program.tensors[program.inputs[0]]
    if features.shape[1:] != tensor.shape[1:]:
        raise ValueError("unexpected model input shape")
    scale = program.tensors[program.outputs[0]].quantization.scale
    table = table_bytes(scale)
    probes = [0,len(labels)//2,len(labels)-1]
    logits = []
    digest = hashlib.sha256()
    for start in range(0,len(labels),batch_size):
        x = tensor.quantization.encode(features[start:start+batch_size])
        digest.update(x.tobytes())
        checks = [i-start for i in probes if start<=i<start+len(x)]
        logits.append(batch(program,x,checks))
        if start%(batch_size*20)==0:
            print(model,start+len(x),"/",len(labels),flush=True)
    scores = np.concatenate(logits)
    probabilities = np.frombuffer(b"".join(softmax(row.tobytes(),table) for row in scores),
                                  dtype=np.int8).reshape(scores.shape)
    a,b = scores.argmax(axis=1),probabilities.argmax(axis=1)
    out = output/f"{model}.predictions.npz"
    np.savez_compressed(out,sample_ids=ids,labels=labels,logits=scores,probabilities=probabilities)
    result = dict(model=model,source_sha256=program.provenance["source_sha256"],
                  physical_board=False,official_benchmark_certified=False,
                  arithmetic="Published INT8 parameters, single rounding, Q20 Softmax, first-index argmax",
                  exact_dot_backend="binary32 with prechecked integer bounds",
                  population=len(labels),inputs_sha256=digest.hexdigest(),**evidence,
                  checked_all_layer_indices=probes,checked_layers=len(program.layers),
                  logits_correct=int((a==labels).sum()),logits_accuracy=float((a==labels).mean()),
                  probability_correct=int((b==labels).sum()),probability_accuracy=float((b==labels).mean()),
                  argmax_changes=int((a!=b).sum()),predictions_sha256=sha(out),
                  sources={name:sha(ROOT/name) for name in (
                      "compiler/tflite_int8.py","compiler/integer_reference.py","compiler/quantization.py",
                      "tools/phase7/softmax.py","tools/phase7/quality.py")})
    (output/f"{model}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(model,"logits",result["logits_correct"],"probabilities",result["probability_correct"],
          "out of",len(labels),flush=True)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-dir",type=Path,default=ROOT/"work/quality")
    parser.add_argument("--output",type=Path,default=ROOT/"work/phase7/quality")
    parser.add_argument("--models",nargs="+",choices=["kws","vww"],default=["kws","vww"])
    parser.add_argument("--batch-size",type=int,default=32)
    args = parser.parse_args()
    if args.batch_size<1:
        parser.error("positive batch size required")
    args.output.mkdir(parents=True,exist_ok=True)
    for name in args.models:
        run(name,args.npz_dir,args.output,args.batch_size)
