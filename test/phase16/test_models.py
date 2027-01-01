"""Checks on the signed models and input splits independent of the compiler."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tflite

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.phase16 import models, original_examples


class TrainedModels(unittest.TestCase):
    def test_provenance(self):
        rows = models.inventory()
        self.assertCountEqual([(r["split"], r["classes"]) for r in rows],
                              [(split, c) for split in ("development", "holdout") for c in (2, 10)])
        self.assertEqual(len(rows), len({r["source_sha256"] for r in rows}))
        self.assertEqual(len(rows), len({r["hashes"]["model.tflite"] for r in rows}))
        self.assertEqual(len(rows), len({tuple(r["widths"]) for r in rows}))
        for row in rows:
            with self.subTest(name=row["name"]):
                model = tflite.Model.GetRootAsModel(models.model_path(row["name"]).read_bytes(), 0)
                graph = model.Subgraphs(0)
                inp = graph.Tensors(graph.Inputs(0))
                out = graph.Tensors(graph.Outputs(0))
                self.assertEqual(inp.Type(), tflite.TensorType.INT8)
                self.assertEqual(out.Type(), tflite.TensorType.INT8)
                self.assertEqual(inp.ShapeAsNumpy().tolist(), [1, *row["input_shape"]])
                self.assertEqual(out.ShapeAsNumpy().tolist(), [1, row["classes"]])
                self.assertGreater(row["litert_correct"], row["evaluation"] / row["classes"])

    def test_disjoint_and_reproducible(self):
        for row in models.inventory():
            name = row["name"]
            with self.subTest(name=name):
                seen_ids, seen_content = set(), set()
                for part in ("calibration", "evaluation"):
                    x, y, ids = models.load_examples(name, part)
                    self.assertEqual(len(x), row[part])
                    self.assertEqual(set(y), set(range(row["classes"])))
                    for key, sample in zip(ids, x, strict=True):
                        self.assertNotIn(key, seen_ids)
                        self.assertNotIn(sample.tobytes(), seen_content)
                        seen_ids.add(key)
                        seen_content.add(sample.tobytes())
                    examples, labels, keys = models.load_examples(name, part, 32)
                    self.assertEqual(len(set(keys)), 32)
                    self.assertEqual(len({e.tobytes() for e in examples}), 32)
                    self.assertLessEqual(np.ptp(np.bincount(labels)), 1)
                    for subset, full in zip(models.load_examples(name, part, 2),
                                            (examples, labels, keys), strict=True):
                        np.testing.assert_array_equal(subset, full[:2])

    def test_invalid_requests(self):
        name = models.inventory()[0]["name"]
        for limit in [0, -1, 1.1, 10**6]:
            with self.assertRaises(ValueError):
                models.load_examples(name, limit=limit)
        with self.assertRaises(ValueError):
            models.load_examples(name, "train")
        with self.assertRaises(ValueError):
            models.model_path("unknown")

    def test_changed_bytes_refused(self):
        row = models.inventory()[0]
        with tempfile.TemporaryDirectory() as path, patch.object(models, "SUITE", Path(path)):
            (Path(path) / "manifest.json").write_text(json.dumps({"models": [row]}))
            folder = Path(path) / row["name"]
            folder.mkdir()
            (folder / "model.tflite").write_bytes(b"changed")
            (folder / "calibration.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "unexpected content"):
                models.model_path(row["name"])
            with self.assertRaisesRegex(ValueError, "unexpected content"):
                models.load_examples(row["name"], "calibration")


class OriginalInputs(unittest.TestCase):
    def test_optional_manifest(self):
        manifest = json.loads(original_examples.MANIFEST.read_text())
        self.assertEqual(set(manifest), {"kws", "vww"})
        for name, row in manifest.items():
            both = row["calibration"] + row["evaluation"]
            self.assertEqual(len({r["id"] for r in both}), 48)
            self.assertEqual(len({r.get("input_sha256", r["sha256"]) for r in both}), 48)
            for part, count in (("calibration", 12), ("evaluation", 36)):
                labels = [r["label"] for r in row[part]]
                self.assertEqual(len(labels), count)
                self.assertEqual(len(set(labels)), 12 if name == "kws" else 2)
                self.assertEqual(np.ptp(np.bincount(labels)), 0)
        kws = json.loads((ROOT / "benchmarks/manifests/kws.evaluation-content.json").read_text())
        known = {row["path"]: row["sha256"] for row in kws["files"][5:]}
        p7 = {row["sha256"] for row in kws["files"][:5]}
        for record in manifest["kws"]["calibration"] + manifest["kws"]["evaluation"]:
            self.assertEqual(known[record["id"]], record["sha256"])
            self.assertNotIn(record["sha256"], p7)

    def test_missing_inputs_stay_offline(self):
        with tempfile.TemporaryDirectory() as path, patch.object(original_examples, "CACHE", Path(path)):
            with patch.object(original_examples, "urlopen") as download:
                with self.assertRaises(FileNotFoundError):
                    models.load_examples("vww")
                download.assert_not_called()

    def test_invalid_source_refused(self):
        data = b"original input"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            original_examples._verify(data, sha256(data + b"!").hexdigest(), "fixture")


if __name__ == "__main__":
    unittest.main()
