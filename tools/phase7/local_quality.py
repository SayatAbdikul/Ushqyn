#!/usr/bin/env python3
"""Check local quantized programs on the complete pinned research splits.

Uses the grouped and compacted local_model graph with its original
calibration. Retains every INT8 ReLU boundary. The first KWS reshape maps
a single-channel input to NCHW and needs no physical reordering.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.phase7.local_models import local_model
from tools.phase7.quality import MANIFESTS, batch, sha, split
from tools.phase7.softmax import softmax, table_bytes
from integer_reference import evaluate
from static_pipeline import execute_layer


def prepare(program):
    """Keep activations as exact per-code maps and run other layers in NHWC."""
    steps = []
    for i,layer in enumerate(program.layers):
        if i==0:
            if layer.op=="Reshape":
                if program.tensors[layer.inputs[0]].shape[-1]!=1:
                    raise ValueError("unexpected input reshape")
            elif layer.op!="Transpose" or layer.attributes["perm"]!=[0,3,1,2]:
                raise ValueError("unexpected input layout")
            steps.append((layer.output,None,None))
        elif layer.op=="Relu":
            values = np.arange(-128,128,dtype=np.int8)
            lut = execute_layer(program,layer,{layer.inputs[0]:values})
            steps.append((layer.output,lut,None))
        else:
            attrs = dict(layer.attributes)
            if layer.op=="AveragePool":
                attrs.setdefault("pads",[0]*4)
            item = replace(layer,attributes=attrs)
            single = replace(program,layers=[item],inputs=layer.inputs,outputs=[layer.output])
            steps.append((layer.output,None,single))
    return steps


def run(model, npz_dir, output, batch_size=32):
    _,program,_,source = local_model(model,"pinned")
    x,labels,ids,evidence = split(model,npz_dir/f"{model}.accuracy.npz")
    tensor = program.tensors[program.inputs[0]]
    if x.shape[1:]!=tensor.shape[1:]:
        raise ValueError("unexpected preprocessed input shape")
    steps = prepare(program)
    table = table_bytes(program.tensors[program.outputs[0]].quantization.scale)
    probes = [0,len(labels)//2,len(labels)-1]
    digest = hashlib.sha256()
    results = []
    for start in range(0,len(labels),batch_size):
        y = tensor.quantization.encode(x[start:start+batch_size])
        digest.update(y.tobytes())
        checks = {i-start:evaluate(program,{tensor.name:y[i-start:i-start+1]})
                  for i in probes if start<=i<start+len(y)}
        for name,lut,layer in steps:
            if lut is not None:
                y = lut[y.astype(np.int16)+128]
            elif layer is not None:
                y = batch(layer,y,[])
            for j,ref in checks.items():
                out = y[j:j+1]
                if out.ndim==4:
                    out = out.transpose(0,3,1,2)
                np.testing.assert_array_equal(out,ref[name],err_msg=name)
        results.append(y)
        if start%(batch_size*25)==0:
            print(model,start+len(y),"/",len(labels),flush=True)
    scores = np.concatenate(results)
    raw = b"".join(softmax(row.tobytes(),table) for row in scores)
    probs = np.frombuffer(raw,dtype=np.int8).reshape(scores.shape)
    a,b = scores.argmax(axis=1), probs.argmax(axis=1)
    correct = int((a==labels).sum())
    original = json.loads((MANIFESTS/f"{model}.static-quality.json").read_text())
    if (original["split_sha256"]!=evidence["npz_sha256"] or original["count"]!=len(labels)
            or original["correct"]!=correct):
        raise ValueError(f"{model} expected {original['correct']} correct logits, got {correct}")
    predictions = output/f"local-{model}.predictions.npz"
    np.savez_compressed(predictions,sample_ids=ids,labels=labels,logits=scores,probabilities=probs)
    result = dict(model=model,kind="local",source_sha256=source["sha256"],
                  calibration_sha256=source["calibration_sha256"],physical_board=False,
                  official_benchmark_certified=False,population=len(labels),**evidence,
                  arithmetic="Local compact INT8 graph, single rounding, Q20 Softmax, first-index argmax",
                  exact_dot_backend="binary32 with prechecked integer bounds",
                  checked_all_layer_indices=probes,checked_layers=len(steps),
                  inputs_sha256=digest.hexdigest(),predictions_sha256=sha(predictions),
                  logits_correct=correct,logits_accuracy=float((a==labels).mean()),
                  probability_correct=int((b==labels).sum()),probability_accuracy=float((b==labels).mean()),
                  argmax_changes=int((a!=b).sum()),matches_archived_logits_count=True,
                  sources={name:sha(ROOT/name) for name in (
                      "tools/phase7/local_models.py","tools/phase7/local_quality.py",
                      "tools/phase7/quality.py","tools/phase7/softmax.py",
                      "tools/phase6/channel_compaction.py","tools/phase6/followup_graph.py",
                      "compiler/integer_reference.py","compiler/quantization.py","compiler/static_pipeline.py")})
    (output/f"local-{model}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(model,"logits",correct,"probabilities",result["probability_correct"],
          "out of",len(labels),"argmax changes",result["argmax_changes"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-dir",type=Path,default=ROOT/"work/quality")
    parser.add_argument("--output",type=Path,default=ROOT/"work/phase7/quality")
    parser.add_argument("--models",nargs="+",choices=["kws","vww"],default=["kws","vww"])
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    for name in args.models:
        run(name,args.npz_dir,args.output)
