"""Logical import, independent arithmetic, and observation contract checks."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tflite as tf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from compiler.phase16.importer import import_model
from compiler.phase16.lower import lower, place
from compiler.phase16.reference import logits_batch, probabilities, reference, residual_pair
from compiler.phase16.trace import check_trace

SONAR = ROOT/'benchmarks/phase16/sonar/model.tflite'
DIGITS = ROOT/'benchmarks/phase16/optdigits/model.tflite'


def _change(path, mutate):
    buf = bytearray(path.read_bytes())
    model = tf.Model.GetRootAsModel(buf, 0)
    mutate(model, model.Subgraphs(0))
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)/'other.tflite'
        dest.write_bytes(buf)
        return import_model(dest)


class ImportTests(unittest.TestCase):
    def test_hash_records_provenance_only(self):
        graph = import_model(SONAR)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'renamed.bin'
            data = SONAR.read_bytes() + b'\0' * 8
            dest.write_bytes(data)
            copy = import_model(dest)
        self.assertEqual(copy.provenance['source_sha256'], sha256(data).hexdigest())
        self.assertNotEqual(graph.provenance['source_sha256'], copy.provenance['source_sha256'])
        self.assertEqual(graph.tensors, copy.tensors)
        self.assertEqual(lower(graph), lower(copy))

    def test_broken_models_fail_at_import(self):
        def weight(m, g):
            g.Tensors(g.Operators(0).Inputs(1)).Quantization().ZeroPointAsNumpy()[0] = 1

        def bias(m, g):
            g.Tensors(g.Operators(0).Inputs(2)).Quantization().ScaleAsNumpy()[0] *= .5

        def overflow(m, g):
            t = g.Tensors(g.Operators(0).Inputs(2))
            m.Buffers(t.Buffer()).DataAsNumpy().view('<i4')[0] = 2**31-1

        def batch(m, g):
            g.Tensors(g.Inputs(0)).ShapeAsNumpy()[0] = 2

        def nonfinite(m, g):
            g.Tensors(g.Inputs(0)).Quantization().ScaleAsNumpy()[0] = np.nan

        def skip(m, g):
            g.Operators(1).InputsAsNumpy()[0] = g.Inputs(0)

        def invalid_softmax(m, g):
            g.Tensors(g.Outputs(0)).Quantization().ZeroPointAsNumpy()[0] = 0

        for mutate, reason in ((weight, 'symmetric zero points'), (bias, 'bias scales'),
                               (overflow, 'INT32 accumulator'), (batch, 'batch-one'),
                               (nonfinite, 'finite'), (skip, 'operator 1 .*sequential'),
                               (invalid_softmax, 'Softmax')):
            with self.subTest(case=mutate.__name__), self.assertRaisesRegex(ValueError, reason):
                _change(SONAR, mutate)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'bad.tflite'
            p.write_bytes(b'not a model')
            with self.assertRaisesRegex(ValueError, 'TFL3'):
                import_model(p)
        with patch.object(tf.QuantizationParameters, 'QuantizedDimension', return_value=0):
            with self.assertRaisesRegex(ValueError, 'quantization axis .*expected 3'):
                import_model(DIGITS)
        with patch.object(tf.OperatorCode, 'BuiltinCode', return_value=tf.BuiltinOperator.ADD):
            with self.assertRaisesRegex(ValueError, 'operator 0 ADD .*unsupported'):
                import_model(SONAR)

    def test_upstream_tensors_against_independent_nhwc_implementation(self):
        from tflite_int8 import load
        from tools.phase7.reference import model_path, reference as nhwc
        for name in ('kws', 'vww'):
            path = model_path(name)
            if not path.exists():
                self.skipTest('download the original upstream models for integration checks')
            graph = import_model(path)
            old = load(path)
            self.assertEqual(graph.tensors, old.tensors)
            self.assertEqual(graph.outputs, old.outputs)
            for a, b in zip(graph.layers, old.layers, strict=True):
                self.assertEqual((a.op, a.attributes, a.inputs, a.output),
                                 (b.op, b.attributes, b.inputs, b.output))
                self.assertEqual(a.parameters.keys(), b.parameters.keys())
                for key in a.parameters:
                    np.testing.assert_array_equal(a.parameters[key], b.parameters[key])
            shape = graph.tensors[graph.inputs[0]].shape
            x = np.random.default_rng(16).integers(-128, 128, shape, np.int8)
            expected = nhwc(name, path, x)
            actual = reference(graph, x)
            for layer in graph.layers[1:]:
                y = expected[int(layer.output[1:])]
                if y.ndim == 4:
                    y = y.transpose(0, 3, 1, 2)
                np.testing.assert_array_equal(actual[layer.output], y)
            probs = probabilities(graph, actual[graph.outputs[0]])
            self.assertEqual(probs, expected[max(expected)].tobytes())

    def test_input_batch_and_class_count(self):
        graph = import_model(SONAR)
        shape = graph.tensors[graph.inputs[0]].shape
        batch = np.random.default_rng(16).integers(-128, 128, (3, *shape[1:]), np.int8)
        logits = logits_batch(graph, batch)
        for x, row in zip(batch, logits, strict=True):
            values = reference(graph, x.tobytes())
            np.testing.assert_array_equal(values[graph.outputs[0]][0], row)
        with self.assertRaisesRegex(ValueError, 'one INT8 input'):
            reference(graph, batch)
        with self.assertRaisesRegex(ValueError, 'INT8'):
            reference(graph, batch[:1].astype(float))
        with self.assertRaisesRegex(ValueError, 'exactly 2'):
            probabilities(graph, bytes(4))
        self.assertEqual(probabilities(graph, bytes(2)), bytes(2))

    def test_residual_join_exhaustive(self):
        graph = residual_pair(4, zero_point=-9)
        codes = np.arange(-128, 128, dtype=np.int8)
        a, b = np.meshgrid(codes, codes)
        x = np.hstack([a.reshape(-1, 4), b.reshape(-1, 4)])[:, None, None, :]
        expected = (a.astype(np.int16) + b + 9).clip(-128, 127).astype(np.int8)
        np.testing.assert_array_equal(logits_batch(graph, x), expected.reshape(-1, 4))
        self.assertFalse(lower(graph).hardware)
        self.assertEqual(probabilities(graph, bytes(4)), bytes([192])*4)

    def test_host_softmax_excludes_padding(self):
        graph = import_model(DIGITS)
        self.assertFalse(lower(graph).hardware)
        self.assertEqual(probabilities(graph, bytes(10)), bytes([26 ^ 128])*10)
        with self.assertRaisesRegex(ValueError, 'exactly 10'):
            probabilities(graph, bytes(12))


class TraceTests(unittest.TestCase):
    def test_raw_write_and_descriptor_validation(self):
        graph = residual_pair(4)
        values = reference(graph, bytes(range(8)))
        tiles = place(lower(graph))
        observed = []
        for tile in tiles:
            data = values[graph.layers[tile.layer].output].tobytes()
            raw = data.ljust(16, b'\0')
            write = data if tile.cfg[19] & 2 else raw
            observed.append(dict(config=tile.cfg.hex(), raw_hex=raw.hex(), write_hex=write.hex()))
        summary = check_trace(graph, tiles, values, observed)
        self.assertEqual(summary['logical_codes'], 8)
        self.assertEqual(summary['padding_raw_bytes'], 24)
        self.assertEqual(summary['padding_write_bytes'], 12)
        for field in ('raw_hex', 'write_hex', 'config'):
            valid = observed[0][field]
            for bad in (valid[:-2], 'ff' + valid[2:]):
                with self.subTest(field=field, bad=bad), self.assertRaises(ValueError):
                    check_trace(graph, tiles, values, [dict(observed[0], **{field: bad}), observed[1]])
        with self.assertRaisesRegex(ValueError, 'live codes missing'):
            check_trace(graph, tiles[:-1], values, observed[:-1])
        with self.assertRaisesRegex(ValueError, 'channel map'):
            bad = replace(tiles[0], channels=(1, 1, 2, 3))
            check_trace(graph, (bad, tiles[1]), values, observed)


if __name__ == '__main__':
    unittest.main()
