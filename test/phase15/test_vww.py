"""Verify Phase 15 VWW activation lifetimes, sparse pages and constant folding."""
from copy import deepcopy
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from tools.phase14.programs import BIAS, CMD, DESC, WEIGHT, prepare, read
from tools.phase15.vww import TABLE, optimize


def pages(code, payload, dst):
    return [payload[a:a+n] for op, a, d, n in code if op == 257 and d == dst]


def bias(data):
    low = np.frombuffer(data, '<u4')[::2]
    return ((low & 0x3ffffff).astype(np.int64) + 2**25) % 2**26 - 2**25


class VwwSchedule(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        prepare(Path(tmp.name))
        cls.src = Path(tmp.name)/'programs'/'original-vww-pinned'

    def setUp(self):
        self.code = list(CMD.iter_unpack((self.src/'commands.bin').read_bytes()))
        self.payload = bytearray((self.src/'payload.bin').read_bytes())
        self.tiles = read(self.src/'tiles.json')

    def compile(self, repeated):
        code, data, tiles = self.code.copy(), self.payload.copy(), deepcopy(self.tiles)
        details = optimize(code, data, tiles, repeated=repeated)
        self.assertEqual(data[-1024:], self.payload[-1024:])
        self.assertEqual(len(tiles), 35 if repeated else 36)
        self.assertEqual([bytes.fromhex(t['config']) for t in tiles], pages(code, data, DESC))
        self.assertEqual([t['weight_dma'] for t in tiles], list(map(len, pages(code, data, WEIGHT))))
        return code, data, tiles, details

    def test_alternating_pages(self):
        before = pages(self.code, self.payload, WEIGHT)
        for repeated in (False, True):
            code, data, tiles, _ = self.compile(repeated)
            banks = [bytearray(8192), bytearray(8192)]
            for i, (t, block) in enumerate(zip(tiles, pages(code, data, WEIGHT), strict=True)):
                j = t['phase14_tile']
                bank = banks[i % 2]
                bank[:len(block)] = block
                if j in (24, 25, 26):
                    continue  # The constant fold changes these weights.
                expected = bytes(before[j])
                if j == 16:
                    expected += before[14][4096:]
                elif j in (18, 20):
                    skipped = 64*(2 if j == 18 else 3)
                    self.assertFalse(any(expected[-skipped:]))
                    expected = expected[:-skipped]
                    self.assertEqual(len(block), len(before[j-1]))
                self.assertEqual(bank[:len(expected)], expected, j)

    def test_split_depthwise_origins(self):
        for repeated in (False, True):
            code, data, tiles, _ = self.compile(repeated)
            for tile, cfg in zip(tiles, pages(code, data, DESC), strict=True):
                if tile['phase14_tile'] not in (17, 19):
                    continue
                # Decode the hardware's signed quartet offset and spatial bank.
                g = int.from_bytes(cfg[20:], 'little')
                groups = cfg[4]
                origin = -((g >> 11) & 127)*4//groups + ((g >> 18) & 3)
                first = tile['first']
                src = next(t['ia'] for t in tiles if t['phase14_tile'] == tile['phase14_tile'])
                self.assertEqual(tile['ia'] + origin*4*groups, src + (first-7)*4*groups)
                self.assertEqual(tile['oa'], first*4*groups)
                self.assertEqual(g & 2047, 24 if first == 0 else 12)
                self.assertEqual(cfg[2], 1 if first == 0 else 0)
                self.assertEqual(cfg[6], 5 if first == 0 else 3)

    def test_strip_memory_lifetimes(self):
        # Label each 16-byte quartet by layer, spatial position and channel
        # group. Check every read before overwriting the next output quartet.
        for repeated in (False, True):
            code, data, tiles, _ = self.compile(repeated)
            memory = {}
            for row, c in zip(tiles, pages(code, data, DESC), strict=True):
                if repeated:
                    self.assertLessEqual(row['oa'] + row['output'], TABLE)
                if row['phase14_tile'] > 8:
                    continue
                layer = row['layer']
                mode, stride, top, left, groups, out_groups, ih, iw, oh, ow = c[:10]
                ia, oa, first = row['ia'], row['oa'], row['first']
                if layer == 1:
                    self.assertEqual(first*12, row['input_ext'])
                    for addr in range(ia, ia+row['input'], 16):
                        memory[addr] = 'RGB'
                for output in range(0, oh*ow, 4):
                    if layer == 1:
                        # Each input quartet contains 48 bytes per RGB row.
                        # All outputs must trail the current read or be disjoint.
                        source = ia+output*12
                        for addr in (source, source+576):
                            self.assertEqual(memory[addr], 'RGB')
                    else:
                        for pixel in range(output, output+4):
                            y, x = divmod(pixel, ow)
                            for dy in range(3 if mode else 1):
                                sy = y*stride-top+dy
                                for dx in range(3 if mode else 1):
                                    sx = x*stride-left+dx
                                    if 0 <= sy < ih and 0 <= sx < iw:
                                        pos = sy*iw+sx
                                        global_top = 1 if layer == 2 else 0
                                        origin = (first//ow*stride+top-global_top)*iw + pos
                                        for ch in range(groups):
                                            addr = (ia+(pos//4*groups+ch)*16) % WEIGHT
                                            self.assertEqual(memory[addr], (layer-1, origin//4, ch))
                    for ch in range(out_groups):
                        addr = (oa+(output//4*out_groups+ch)*16) % WEIGHT
                        memory[addr] = (layer, (first+output)//4, ch)
            start = next(t['ia'] for t in tiles if t['phase14_tile'] == 9)
            for i in range(24*24//4):
                for ch in range(8):
                    self.assertEqual(memory[start+(i*8+ch)*16], (5, i, ch))

    def test_fold_is_exact(self):
        code, data, tiles, details = self.compile(False)
        self.assertEqual(details['fold']['corrected_sum'], [5124232, 5241532])
        i = next(i for i, t in enumerate(tiles) if t['phase14_tile'] == 26)
        old = np.frombuffer(pages(self.code, self.payload, WEIGHT)[26], np.int8).reshape(7,20,4)
        new = np.frombuffer(pages(code, data, WEIGHT)[i], np.int8).reshape(7,16,4)
        before = bias(pages(self.code, self.payload, BIAS)[26])
        after = bias(pages(code, data, BIAS)[i])
        rng = np.random.default_rng(15)
        x = rng.integers(-128, 128, size=(256,20), dtype=np.int64)
        x[:,12] = -122
        y = np.delete(x[:,:17], 12, axis=1)
        np.testing.assert_array_equal(x @ old.transpose(1,0,2).reshape(20,28) + before,
                                      y @ new.transpose(1,0,2).reshape(16,28) + after)

    def test_reject_unproved_transformations_atomically(self):
        weights, biases = ([a for op, a, d, n in self.code if op == 257 and d == target]
                           for target in (WEIGHT, BIAS))
        for offset, error in ((biases[25]+12*8, 'provably constant'),
                              (weights[26]+17*4, 'padding weights'),
                              (biases[17]+106*8+4, 'inactive VWW row'),
                              (weights[4], 'strip parameters')):
            blob = self.payload.copy()
            struct.pack_into('<I', blob, offset, 0 if offset == biases[25]+12*8 else 1)
            saved = blob.copy()
            with self.assertRaisesRegex(ValueError, error):
                optimize(self.code, blob, self.tiles, repeated=False)
            self.assertEqual(saved, blob)
            self.assertEqual(len(self.tiles), 33)
            self.assertEqual(len(self.code), 174)

    def test_reject_unsafe_strip_and_table(self):
        self.code[3] = (257, 8, 4096, 16704)
        with self.assertRaisesRegex(ValueError, 'RGB dependency'):
            optimize(self.code, self.payload, self.tiles, repeated=True)
        self.code[3] = (257, 0, 4096, 16704)
        self.code[-5] = (257, 0x28000, 0, 1024)
        with self.assertRaisesRegex(ValueError, 'score or table'):
            optimize(self.code, self.payload, self.tiles, repeated=True)
