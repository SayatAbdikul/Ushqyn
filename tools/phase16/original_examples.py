"""Fetch or verify optional KWS and VWW examples for Phase 16.

These small, balanced partitions are for compiler checks only. No command
other than this explicit download step needs network access to read them.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "work/phase16/models_original"
MANIFEST = ROOT / "benchmarks/phase16/original_inputs.json"


def _verify(raw, digest, name):
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"unexpected SHA-256 for {name}")
    return raw


def _fetch(job):
    url, path, digest = job
    if path.is_file():
        _verify(path.read_bytes(), digest, path)
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                raw = response.read(2_000_000)
            path.write_bytes(_verify(raw, digest, path))
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def _tensor(record):
    path = CACHE / record["id"]
    if not path.exists():
        raise FileNotFoundError(f"missing {path}. Run python -m tools.phase16.original_examples")
    data = _verify(path.read_bytes(), record["sha256"], path)
    if path.suffix == ".bin":
        return np.frombuffer(data, np.int8).reshape(49, 10, 1)
    from PIL import Image
    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
    inputs = (np.asarray(rgb, np.int16) - 128).astype(np.int8)
    _verify(inputs.tobytes(), record["input_sha256"], f"{path} INT8 pixels")
    return inputs


def load_original(name, part):
    """Read the cached input files and verify their raw and logical bytes."""
    row = json.loads(MANIFEST.read_text())[name]
    labels_path = CACHE / f"{name}.labels.csv"
    if not labels_path.exists():
        raise FileNotFoundError(f"missing {labels_path}. Run python -m tools.phase16.original_examples")
    data = _verify(labels_path.read_bytes(), row["labels_sha256"], labels_path)
    labels = {Path(f).stem: int(label) for f, _, label in csv.reader(data.decode().splitlines())}
    records = row["calibration"] + row["evaluation"]
    if (len({r["id"] for r in records}) != len(records)
            or len({r.get("input_sha256", r["sha256"]) for r in records}) != len(records)
            or any(labels[Path(r["id"]).stem] != r["label"] for r in records)):
        raise ValueError(f"duplicate or incorrectly labeled examples for {name}")
    rows = row[part]
    return (np.stack([_tensor(r) for r in rows]),
            np.array([r["label"] for r in rows], np.int64),
            np.array([r["id"] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="verify existing files only")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    if not args.offline:
        CACHE.mkdir(parents=True, exist_ok=True)
        jobs = []
        for name, row in manifest.items():
            jobs.append((row["labels_url"], CACHE / f"{name}.labels.csv", row["labels_sha256"]))
            for record in row["calibration"] + row["evaluation"]:
                jobs.append((row["url"] + record["id"], CACHE / record["id"], record["sha256"]))
        with ThreadPoolExecutor(max_workers=5) as workers:
            list(workers.map(_fetch, jobs))
    for name in manifest:
        for part in ("calibration", "evaluation"):
            x, _, _ = load_original(name, part)
            print(name, part, len(x), "verified")


if __name__ == "__main__":
    main()
