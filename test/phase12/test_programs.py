"""Check Phase 12 operand packing, tail folding and the original score contract."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD
from tools.phase7.release import read
from tools.phase7.simulate_bridge import fixture_info
from tools.phase11.programs import BIAS, DESC, RUN, SHIFT, WAIT, WEIGHT
from tools.phase12.layout import expand
from tools.phase12.programs import geometry, prepare
from tools.phase12.trim import fold_constants


def program(folder):
    return (read(folder/'tiles.json'), list(CMD.iter_unpack((folder/'commands.bin').read_bytes())),
            bytearray((folder/'payload.bin').read_bytes()))


def pages(rows, data, dst):
    return [data[a:a+n] for op, a, d, n in rows if op == 257 and d == dst]


class Programs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        base = Path(tmp.name)
        prepare(base)
        cls.before = base/'baseline/programs'
        cls.after = base/'programs'
        cls.fixtures = load_fixtures(cls.after, fast=True)

    def test_programs(self):
        self.assertEqual(len(self.fixtures), 14)
        for f in self.fixtures:
            name = f.row['name']
            fixture_info(self.after/name, fast=True)
            old, baseline, _ = program(self.before/name)
            tiles, commands, data = program(self.after/name)
            self.assertEqual(len(tiles), len(old))
            self.assertEqual(len(commands), len(baseline))
            self.assertEqual([c for c in commands if c[0] != 257],
                             [c for c in baseline if c[0] != 257])
            inputs = f.files['input.bin']
            if f.row['model'] == 'vww':
                self.assertEqual([(a,n) for op,a,d,n in commands[:-6] if op == 257 and d < WEIGHT],
                                 [(0,22240), (21504,16096)])
                inputs = expand(inputs)
            self.assertEqual(inputs, (self.before/name/'input.bin').read_bytes())
            for filename in ('output.bin', 'probabilities.bin', 'checks.txt'):
                self.assertEqual(f.files[filename], (self.before/name/filename).read_bytes())
            for tile, old_tile in zip(tiles, old, strict=True):
                for key in ('layer', 'first', 'mode', 'ia', 'oa', 'retained'):
                    self.assertEqual(tile[key], old_tile[key])
                self.assertLess(tile['bound'], 2**20)
            runs = [pc for pc, row in enumerate(commands) if row == RUN]
            for pc, t, w, b, s in zip(runs, tiles, pages(commands, data, WEIGHT),
                                      pages(commands, data, BIAS), pages(commands, data, SHIFT),
                                      strict=True):
                cfg = bytes.fromhex(t['config'])
                self.assertEqual((len(w), len(b), len(s)),
                                 (t.get('weight_dma', t['weights']), cfg[5]*32, cfg[5]*8))
                self.assertEqual(int.from_bytes(cfg[10:12], 'little'), t['k'])
                self.assertEqual(bool(cfg[19] & 128), t.get('sparse', False))
                self.assertEqual(bool(cfg[19] & 64), t.get('vertical', False))
                self.assertEqual(int.from_bytes(cfg[20:22], 'little') & 2047, cfg[8]*cfg[9])
                op, addr, dst, n = commands[pc-1]
                self.assertEqual((op, dst, n), (257, DESC, 24))
                self.assertEqual(data[addr:addr+n], cfg)
                if not (cfg[19] & 1 or 'input_ext' in t):
                    self.assertEqual(commands[pc-2], WAIT)
                    op, src, dst, length = commands[pc-3]
                    self.assertEqual((op, dst, src+length), (257, SHIFT, addr))
                    self.assertEqual((addr-1)//64, (addr+n-1)//64)
            if name.startswith('local-kws-'):
                self.assertEqual(commands, baseline)
                # Local KWS uses the dense path with only the new geometry.
                for tile, pc in zip(tiles, runs, strict=True):
                    addr = commands[pc-1][1]
                    data[addr+20:addr+24] = bytes(4)
                    tile['config'] = data[addr:addr+24].hex()
                self.assertEqual(tiles, old)
                self.assertEqual(data, (self.before/name/'payload.bin').read_bytes())

    def test_alternating_weight_pages(self):
        # Reconstruct both 8 KiB pages through every RUN. An early suffix
        # must survive the intervening depthwise RUN on the other page.
        for f in self.fixtures:
            name = f.row['name']
            if not name.startswith('original-vww-'):
                continue
            _, before, source = program(self.before/name)
            plan, after, data = program(self.after/name)
            old = pages(before, source, WEIGHT)
            banks = [bytearray([0x5a])*8192, bytearray([0xa5])*8192]
            i = 0
            for op, addr, dst, n in after:
                bank = banks[i%2]
                if op == 257 and WEIGHT <= dst < BIAS:
                    self.assertLessEqual(dst-WEIGHT+n, 8192)
                    bank[dst-WEIGHT:dst-WEIGHT+n] = data[addr:addr+n]
                    if i in (14, 16):
                        self.assertEqual(n, {14: 6480, 16: 3840}[i])
                elif op == 2:
                    if i in (14, 15, 16):
                        self.assertEqual(bank[:plan[i]['weights']], old[i])
                    i += 1
            self.assertEqual(i, len(plan))

    def test_geometry(self):
        for f in self.fixtures:
            for t in read(self.after/f.row['name']/'tiles.json'):
                c = bytes.fromhex(t['config'])
                if c[0] != 1:
                    self.assertEqual(int.from_bytes(c[20:], 'little'), c[8]*c[9])
                    continue
                # Decode the actual increments. Check all address origins,
                # including negative padding and row changes within a block.
                _, stride, top, left, groups, _, _, iw, oh, ow = c[:10]
                shape = int.from_bytes(c[20:], 'little')
                row = -((shape >> 11) & 127)
                bank = (shape >> 18) & 3
                for p in range(oh*ow):
                    y, x = divmod(p, ow)
                    block, lane = divmod((y*stride-top)*iw + x*stride-left, 4)
                    self.assertEqual((row, bank), (block*groups, lane))
                    step = stride
                    if x+1 == ow:
                        row += shape >> 26
                        step = ((iw-ow+1)*stride) % 4
                    carry, bank = divmod(bank+step, 4)
                    row += carry*groups
        cfg = bytearray(24)
        cfg[8] = cfg[9] = 64
        with self.assertRaisesRegex(ValueError, 'pixel count'):
            geometry(cfg)
        cfg[:11] = bytes([1, 1, 1, 1, 64, 64, 4, 8, 4, 8, 9])
        with self.assertRaisesRegex(ValueError, 'row offset'):
            geometry(cfg)

    def test_vww_rows(self):
        for kind in ('original', 'local'):
            name = kind+'-vww-pinned'
            _, before, source = program(self.before/name)
            plan, after, data = program(self.after/name)
            weights, original = pages(after, data, WEIGHT), pages(before, source, WEIGHT)
            for i in (1, 3, 5, 7, 9, 11, 13):
                c = bytes.fromhex(plan[i]['config'])
                producer = bytes.fromhex(plan[i-1]['config'])
                self.assertTrue(c[15] & 128)
                self.assertEqual((producer[15] >> 4) & 7, (c[15] >> 1) & 7)
                current = np.frombuffer(weights[i], np.int8).reshape(-1, 3, 4, 4)
                prev = np.frombuffer(original[i], np.int8).reshape(-1, 10, 4)
                self.assertFalse(current[:, :, 3].any())
                np.testing.assert_array_equal(current[:, :, :3].reshape(-1, 9, 4), prev[:, :9])
            if kind == 'local':
                self.assertEqual(weights[-3:], original[-3:])

    def test_constant_tail(self):
        # Compare corrected classifier sums before scaling. This tests all
        # four lanes including both padded classes on varied live inputs.
        rng = np.random.default_rng(12)
        for f in self.fixtures:
            name = f.row['name']
            if not name.startswith('original-vww-'):
                self.assertEqual(f.row['source']['omitted_channels'], 0)
                continue
            _, before, source = program(self.before/name)
            plan, after, data = program(self.after/name)
            point, pool, head = plan[-3:]
            self.assertEqual(point['omitted_channels'], 232)
            self.assertEqual(pool['omitted_channels'], 232)
            self.assertEqual(head['k'], 24)
            self.assertEqual((point['output'], pool['input'], pool['output'], head['input']),
                             (288, 288, 96, 96))
            for dst in (WEIGHT, BIAS, SHIFT):
                old, new = pages(before, source, dst), pages(after, data, dst)
                for i in (-3, -2):
                    self.assertEqual(new[i], old[i][:len(new[i])])
            def logits(rows, payload, x):
                w = np.frombuffer(pages(rows, payload, WEIGHT)[-1], np.int8).reshape(-1, 4)
                q = np.frombuffer(pages(rows, payload, BIAS)[-1], '<i4').reshape(4, 2)
                return x @ w + q[:, 0]
            x = rng.integers(-128, 128, (128, 256), dtype=np.int64)
            x[:, 24:] = -128
            np.testing.assert_array_equal(logits(before, source, x), logits(after, data, x[:, :24]))

    def test_changed_constants(self):
        # Changing any term of the final group invalidates suffix elimination.
        for dst, relative in [(WEIGHT, -1), (BIAS, -8)]:
            tiles, rows, data = program(self.before/'original-vww-pinned')
            _, addr, _, n = [r for r in rows if r[0] == 257 and r[2] == dst][-3]
            struct.pack_into('<i' if dst == BIAS else 'b', data, addr+n+relative, 1)
            self.assertEqual(fold_constants(tiles, rows, data), 0)
        tiles, rows, data = program(self.before/'original-vww-pinned')
        _, addr, _, n = [r for r in rows if r[0] == 257 and r[2] == BIAS][-2]
        struct.pack_into('<i', data, addr+n-8, 0)
        with self.assertRaisesRegex(ValueError, 'non-constant average pool'):
            fold_constants(tiles, rows, data)
        tiles, rows, data = program(self.before/'original-vww-pinned')
        _, addr, _, _ = [r for r in rows if r[0] == 257 and r[2] == BIAS][-1]
        struct.pack_into('<i', data, addr, 2**31-1)
        with self.assertRaisesRegex(ValueError, 'classifier arithmetic range'):
            fold_constants(tiles, rows, data)
