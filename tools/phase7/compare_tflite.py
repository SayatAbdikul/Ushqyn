"""Optional cross-check with the pinned TensorFlow Lite conversion environment.

Run after quality.py. The comparison fails unless the interpreter sees the
exact same signed input bytes. Both argmax results use probability vectors.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def compare(name, quality, data):
    result = json.loads((quality/f"{name}.json").read_bytes())
    split = data/f"{name}.accuracy.npz"
    predictions = quality/f"{name}.predictions.npz"
    manifests = ROOT/"benchmarks/manifests"
    labels = json.loads((manifests/f"{name}.data.json").read_bytes())
    spec = json.loads((manifests/f"{name}.json").read_bytes())
    model_file, = (f for f in spec["files"] if f["sha256"]==result["source_sha256"])
    path = ROOT/"work/upstream"/model_file["path"]
    if (sha(split)!=result["npz_sha256"] or sha(predictions)!=result["predictions_sha256"]
            or sha(path)!=result["source_sha256"]):
        raise ValueError("model, input data or predictions have changed")
    runner = tf.lite.Interpreter(model_path=str(path),num_threads=1)
    runner.allocate_tensors()
    src, = runner.get_input_details()
    dst, = runner.get_output_details()
    scale,zero = src["quantization"]
    with np.load(split,allow_pickle=False) as dataset, np.load(predictions,allow_pickle=False) as ours:
        samples = dataset[labels["input_name"]]
        expected = ours["probabilities"]
        truth = ours["labels"]
        np.testing.assert_array_equal(dataset["sample_ids"],ours["sample_ids"])
        np.testing.assert_array_equal(dataset["labels"],truth)
    actual = np.empty_like(expected)
    h = hashlib.sha256()
    for i,x in enumerate(samples):
        scaled = np.asarray(x/scale,dtype=np.float64)
        codes = np.clip(np.copysign(np.floor(np.abs(scaled)+0.5),scaled)+zero,-128,127).astype(np.int8)
        h.update(codes.tobytes())
        runner.set_tensor(src["index"],codes)
        runner.invoke()
        actual[i] = runner.get_tensor(dst["index"])[0]
    if h.hexdigest()!=result["inputs_sha256"]:
        raise ValueError("different model input byte stream")
    top = actual.argmax(axis=1)
    delta = abs(actual.astype(np.int16)-expected)
    report = dict(model=name,tensorflow=tf.__version__,input_sha256=h.hexdigest(),
                  model_sha256=sha(path),quality_sha256=sha(quality/f"{name}.json"),
                  split=result["split"],population=len(top),tflite_correct=int((top==truth).sum()),
                  phase7_correct=result["probability_correct"],max_code_error=int(delta.max()),
                  argmax_disagreements=int((top!=expected.argmax(axis=1)).sum()),
                  unequal_vectors=int((delta.max(axis=1)>0).sum()),physical_board=False,
                  official_benchmark_certified=False)
    (quality/f"{name}.tflite.json").write_text(json.dumps(report,indent=2)+"\n")
    print(name,report["tflite_correct"],"correct,",report["argmax_disagreements"],"argmax differences",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-dir",type=Path,default=ROOT/"work/quality")
    parser.add_argument("--quality",type=Path,default=ROOT/"work/phase7/quality")
    args = parser.parse_args()
    for model in ("kws","vww"):
        compare(model,args.quality,args.npz_dir)
