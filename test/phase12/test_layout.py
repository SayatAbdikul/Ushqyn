"""Check the VWW RGB stream independently of the FPGA address generator."""
import unittest

import numpy as np

from tools.phase11 import layout as old
from tools.phase12.layout import HALO, ORDER, PITCH, compact, expand, pack_input


class RGBLayout(unittest.TestCase):
    def test_pixel_slots(self):
        # Each byte depends on row, column and channel. Use distinct
        # coefficients so swapped taps produce different values.
        y, x, c = np.indices((96, 96, 3))
        image = ((17*y + 23*x + 71*c) % 256).astype(np.uint8)
        packed = pack_input(image.tobytes(), 'vww')
        self.assertEqual(len(packed), 37600)
        self.assertEqual(packed[-HALO:], bytes([128])*HALO)
        rows = np.frombuffer(packed[:-HALO], np.uint8).reshape(48, 12, 4, 4, 4)
        padded = np.pad(image, ((0, 1), (0, 1), (0, 0)), constant_values=128)
        for lane in range(4):
            start = 2*lane
            first = rows[:, :, ::2, lane].transpose(0, 2, 1, 3).reshape(96, 12, 4)
            second = rows[:, :, 1::2, lane].transpose(0, 2, 1, 3).reshape(96, 12, 4)
            np.testing.assert_array_equal(first[:, :, :3], image[:, start::8])
            np.testing.assert_array_equal(first[:, :, 3], image[:, start+1::8, 0])
            np.testing.assert_array_equal(second[:, :, :2], image[:, start+1::8, 1:])
            # The first lane's spare slot carries the final lane's blue.
            expected = padded[:96, 8::8, 2] if lane == 0 else padded[:96, start+2::8, 0]
            np.testing.assert_array_equal(second[:, :, 2], expected)
            np.testing.assert_array_equal(second[:, :, 3], padded[:96, start+2::8, 1])

    def test_reversible_inputs(self):
        rng = np.random.default_rng(12)
        pixels = rng.integers(0, 256, (96, 96, 3), dtype=np.uint8)
        original = pixels.tobytes()
        local = pixels.transpose(2, 0, 1).tobytes()
        packed = pack_input(original, 'vww')
        self.assertEqual(packed, pack_input(local, 'vww', 'local'))
        for kind, data in [('original', original), ('local', local)]:
            baseline = old.pack_input(data, 'vww', kind)
            self.assertEqual(expand(packed), baseline)
            self.assertEqual(compact(baseline), packed)
            features = rng.bytes(490)
            self.assertEqual(pack_input(features, 'kws', kind), old.pack_input(features, 'kws', kind))
        self.assertEqual(28*PITCH+HALO, 22240)
        self.assertEqual(20*PITCH+HALO, 16096)
        self.assertEqual(sorted(ORDER), list(range(28)))

    def test_bad_streams(self):
        raw = bytes(27648)
        old_stream = bytearray(old.pack_input(raw, 'vww'))
        # First window's right red must equal the next one's left red.
        old_stream[2] ^= 1
        with self.assertRaisesRegex(ValueError, 'overlap'):
            compact(old_stream)
        rgb = pack_input(raw, 'vww')
        with self.assertRaisesRegex(ValueError, 'size'):
            expand(rgb[1:])
        with self.assertRaisesRegex(ValueError, 'padding'):
            expand(rgb[:-1] + b'\0')
