"""Train independent classifiers on pinned UCI data and export signed INT8.

Run from the repository root with python -m tools.phase16.models_train.
Only this offline training command requires PyTorch and LiteRT.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from tools.phase16.models import evaluate_litert
from tools.phase16.models_export import export


ROOT = Path(__file__).resolve().parents[2]
SOURCE = "https://archive.ics.uci.edu/static/public/"
# Each entry defines the data snapshot, seed, stem and subsequent layers.
# A zero denotes a 3x3 depthwise convolution. A positive width denotes 1x1.
RECIPES = {
    "sonar": ("151/connectionist+bench+sonar+mines+vs+rocks.zip",
              "088b0b6813fb5ab84736bc2a1e3d6bb886e317520d2f2c04152e2ed65af7a18d",
              1601, (1, 3), (24, 40, 16), 75),
    "optdigits": ("80/optical+recognition+of+handwritten+digits.zip",
                  "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
                  1602, (4, 4), (16, 0, 24, 0, 48), 22),
    "ionosphere": ("52/ionosphere.zip",
                   "4d218ece62756c99659011a13052d06464f13cb2b3d0410ce2aef16de1403860",
                   1603, (2, 3), (12, 0, 20, 32), 65),
    "pendigits": ("81/pen+based+recognition+of+handwritten+digits.zip",
                  "1e02bea023613c2b11c9492f6f34caf975420455934f3527d270cee9a1f03b64",
                  1604, (1, 5), (32, 48), 34),
}
DEVELOPMENT = ("sonar", "optdigits")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(folder, name):
    url, checksum, *_ = RECIPES[name]
    path = folder / (name + ".zip")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(SOURCE + url, timeout=90) as response:
            data = response.read(2_000_000)
        if sha(data) != checksum:
            raise ValueError(f"unexpected download for {name}")
        path.write_bytes(data)
    if sha(path.read_bytes()) != checksum:
        raise ValueError(f"changed source {path}")
    return path


def records(path, name):
    """Return quantized NHWC features, labels, source IDs and test indices."""
    def read(filename):
        return np.loadtxt(io.BytesIO(archive.read(filename)), delimiter=",", dtype=str)

    def ids(filename, rows):
        return [f"{filename}#{i}" for i in range(1, len(rows) + 1)]

    with ZipFile(path) as archive:
        if name in ("optdigits", "pendigits"):
            train, test = name + ".tra", name + ".tes"
            a, b = read(train), read(test)
            data = np.concatenate([a, b])
            keys = ids(train, a) + ids(test, b)
            evaluation = np.arange(len(a), len(data))
            y = data[:, -1].astype(np.int64)
        else:
            filename, positive = ("sonar.all-data", "M") if name == "sonar" else ("ionosphere.data", "g")
            data = read(filename)
            keys = ids(filename, data)
            y = (data[:, -1] == positive).astype(np.int64)
            evaluation = None
    x = data[:, :-1].astype(np.float64)
    scale, zp = 1/255, -128
    if name == "optdigits":
        x = np.pad(x.reshape(-1, 8, 8, 1) / 16, ((0, 0), (0, 1), (0, 1), (0, 0)))
    elif name == "pendigits":
        # Seven line segments, each represented by its two pen coordinates.
        points = x.reshape(-1, 8, 2) / 100
        x = np.concatenate([points[:, :-1], points[:, 1:]], axis=2)[:, None]
    elif name == "sonar":
        x = np.sqrt(x).reshape(-1, 1, 15, 4)
    else:
        scale, zp = 1/127, 0
        x = np.pad(x, ((0, 0), (0, 8))).reshape(-1, 3, 7, 2)
    codes = np.clip(np.rint(x / scale) + zp, -128, 127).astype(np.int8)
    return codes, y, np.asarray(keys), evaluation, (scale, zp)


def partition(codes, y, evaluation, rng):
    # Keep official test sets intact. Remove any duplicate evaluation tensors
    # from the training pool before drawing a class-balanced calibration set.
    labels = np.unique(y)
    if evaluation is None:
        indices = [rng.permutation(np.flatnonzero(y == c)) for c in labels]
        evaluation = np.concatenate([ix[:round(len(ix) / 4)] for ix in indices])
    used = {codes[i].tobytes() for i in evaluation}
    remaining = []
    for i, row in enumerate(codes):
        if row.tobytes() not in used:
            remaining.append(i)
            used.add(row.tobytes())
    pool = np.asarray(remaining)
    per_class = 16 if len(labels) == 2 else 10
    groups = [rng.permutation(pool[y[pool] == c]) for c in labels]
    calibration = np.stack([ix[:per_class] for ix in groups], axis=1).ravel()
    train = np.concatenate([ix[per_class:] for ix in groups])
    return train, calibration, evaluation


def train_model(data, labels, kernel, widths, epochs, rng):
    channels = data.shape[1]
    layers = []
    for i, width in enumerate(widths):
        size = kernel if i == 0 else (1 if width else 3)
        block = nn.Conv2d(channels, width or channels, size, padding="same",
                          groups=1 if width else channels, bias=False)
        channels = width or channels
        layers.append(nn.Sequential(block, nn.BatchNorm2d(channels), nn.ReLU()))
    net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                        nn.Linear(channels, len(torch.unique(labels))))
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for _ in range(epochs):
        indices = rng.permutation(len(labels))
        for start in range(0, len(labels), 96):
            batch = indices[start:start+96]
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(data[batch]), labels[batch])
            loss.backward()
            optimizer.step()
        schedule.step()
    return net.eval()


def serialize(net, shape, quant, calibration):
    layers = []
    x = calibration
    for conv, bn, relu in net[:-3]:
        folded = nn.utils.fuse_conv_bn_eval(conv, bn)
        x = relu(folded(x))
        layers.append((folded.weight.numpy(), folded.bias.numpy(), folded.groups > 1,
                       max(1e-5, float(x.max()))))
    logits = net(calibration)
    classifier = net[-1]
    head = (classifier.weight.numpy(), classifier.bias.numpy(), float(logits.abs().max()))
    return export(shape, quant, layers, head)


def build(name, data_dir, destination):
    source, digest, seed, kernel, widths, epochs = RECIPES[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y, ids, evaluation, quant = records(fetch(data_dir, name), name)
    train, cal, test = partition(x, y, evaluation, rng)
    inputs = (torch.from_numpy(x).permute(0, 3, 1, 2).float() - quant[1]) * quant[0]
    net = train_model(inputs[train], torch.from_numpy(y[train]), kernel, widths, epochs, rng)
    with torch.no_grad():
        model = serialize(net, x.shape[1:], quant, inputs[cal])
        float_correct = int((net(inputs[test]).argmax(dim=1).numpy() == y[test]).sum())
    probs = evaluate_litert(model, x[test])
    folder = destination / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.tflite").write_bytes(model)
    files = {"model.tflite": sha(model)}
    for key, rows in [("calibration", cal), ("evaluation", test)]:
        path = folder / f"{key}.npz"
        np.savez_compressed(path, inputs=x[rows], labels=y[rows], ids=ids[rows])
        files[path.name] = sha(path.read_bytes())
    row = dict(name=name, split="development" if name in DEVELOPMENT else "holdout",
               classes=len(np.unique(y)), input_shape=list(x.shape[1:]),
               source=SOURCE + source, source_sha256=digest, seed=seed, epochs=epochs,
               kernel=kernel, widths=widths, train=len(train), calibration=len(cal), evaluation=len(test),
               train_ids_sha256=sha("\n".join(ids[train]).encode()), float_correct=float_correct,
               litert_correct=int((probs.argmax(axis=1) == y[test]).sum()),
               litert_probabilities_sha256=sha(probs.tobytes()), hashes=files)
    print(name, float_correct, row["litert_correct"], "correct out of", len(test), flush=True)
    return row


def main():
    import importlib.metadata as metadata
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "work/phase16/models_data")
    parser.add_argument("--output", type=Path, default=ROOT / "work/phase16/models_rebuilt")
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    names = DEVELOPMENT if args.development_only else RECIPES
    models = [build(name, args.source, args.output) for name in names]
    versions = {p: metadata.version(p) for p in ("torch", "numpy", "tflite", "flatbuffers", "ai-edge-litert")}
    manifest = dict(versions=versions, models=models)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
