"""Read the pinned Phase 16 networks and their labeled INT8 examples."""
import hashlib
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np


SUITE = Path(__file__).resolve().parents[2] / "benchmarks/phase16"


def inventory():
    return json.loads((SUITE / "manifest.json").read_text())["models"]


def _entry(name):
    for row in inventory():
        if row["name"] == name:
            return row
    raise ValueError(f"unknown model {name}")


def _verified(row, filename):
    path = SUITE / row["name"] / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != row["hashes"][filename]:
        raise ValueError(f"unexpected content in {path}")
    return path


def model_path(name):
    return _verified(_entry(name), "model.tflite")


def _sample(inputs, labels, ids, classes, limit):
    """Keep complete partitions in source order. Interleave labels for small screens."""
    if limit is None:
        return inputs, labels, ids
    if not isinstance(limit, int) or limit < 1 or limit > len(inputs):
        raise ValueError("example limit must be a positive integer within this partition")
    groups = [np.flatnonzero(labels == c) for c in range(classes)]
    selected = []
    seen = set()
    for indices in zip_longest(*groups):
        for index in indices:
            if index is None:
                continue
            key = inputs[index].tobytes()
            if key in seen:
                continue
            seen.add(key)
            selected.append(index)
            if len(selected) == limit:
                return inputs[selected], labels[selected], ids[selected]
    raise ValueError(f"partition contains fewer than {limit} distinct inputs")


def load_examples(name, part="evaluation", limit=None):
    """Return (NHWC int8 inputs, integer labels, source IDs). No network access."""
    if part not in ("evaluation", "calibration"):
        raise ValueError(f"unknown partition {part}")
    if name in ("kws", "vww"):
        from tools.phase16.original_examples import load_original
        return _sample(*load_original(name, part), 12 if name == "kws" else 2, limit)
    row = _entry(name)
    with np.load(_verified(row, part + ".npz"), allow_pickle=False) as data:
        inputs, labels, ids = data["inputs"], data["labels"], data["ids"]
    count = row[part]
    if (inputs.shape != (count, *row["input_shape"]) or inputs.dtype != np.int8
            or labels.shape != (count,) or labels.dtype != np.int64
            or np.any((labels < 0) | (labels >= row["classes"]))
            or ids.shape != (count,) or len(set(ids)) != count):
        raise ValueError(f"invalid {part} partition for {name}")
    return _sample(inputs, labels, ids, row["classes"], limit)


def evaluate_litert(model, x):
    from ai_edge_litert.interpreter import Interpreter, OpResolverType
    runner = Interpreter(model_content=model, num_threads=1,
                         experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    runner.allocate_tensors()
    inp, = runner.get_input_details()
    out, = runner.get_output_details()
    predictions = []
    for item in x:
        runner.set_tensor(inp["index"], item[None])
        runner.invoke()
        predictions.append(runner.get_tensor(out["index"])[0])
    return np.stack(predictions)
