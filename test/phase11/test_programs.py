"""Check Phase 11 operand packing, memory lifetimes and launch streams."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD
from tools.phase7.pack_input import pack_input as phase7_pack
from tools.phase7.release import read
from tools.phase7.simulate_bridge import fixture_info
from tools.phase11.layout import compact, expand, pack_input
from tools.phase11.programs import DESC, SHIFT, WEIGHT, RUN, WAIT, prepare


def weights(path):
    payload = (path/'payload.bin').read_bytes()
    pages = [payload[a:a+n] for op, a, dst, n in CMD.iter_unpack((path/'commands.bin').read_bytes())
             if op == 257 and dst == WEIGHT]
    return zip(read(path/'tiles.json'), pages, strict=True)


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

    def test_pack_raw_inputs(self):
        rng = np.random.default_rng(11)
        for kind in ('original', 'local'):
            for model, n in (('kws', 490), ('vww', 27648)):
                data = rng.bytes(n)
                packed = pack_input(data, model, kind)
                before = phase7_pack(data, model, kind)
                self.assertEqual(expand(packed) if model == 'vww' else packed, before)

    def test_invalid_windows(self):
        invalid = bytearray(phase7_pack(bytes(27648), 'vww', 'original'))
        invalid[16+2] ^= 1  # bottom row must agree with the following window
        with self.assertRaisesRegex(ValueError, 'overlap'):
            compact(invalid)
        with self.assertRaisesRegex(ValueError, 'size'):
            expand(bytes(46991))

    def test_fixture_and_commands(self):
        self.assertEqual(len(self.fixtures), 14)
        for f in self.fixtures:
            name, files = f.row['name'], f.files
            vww = f.row['model'] == 'vww'
            fixture_info(self.after/name, fast=True)
            for filename in ('input.bin', 'output.bin', 'probabilities.bin', 'checks.txt'):
                data = files[filename]
                if vww and filename == 'input.bin':
                    self.assertEqual(len(data), 46992)
                    data = expand(data)
                self.assertEqual(data, (self.before/name/filename).read_bytes())
            tiles = read(self.after/name/'tiles.json')
            self.assertEqual(len(tiles), 33 if vww else 11)
            rows = list(CMD.iter_unpack(files['commands.bin'][:-96]))
            self.assertEqual(sum(r[0] == 1 for r in rows), 1)
            self.assertEqual([(a,b,n) for op,a,b,n in rows if op == 257 and b < WEIGHT],
                             [(t['input_ext'], t['ia'], t['input']) for t in tiles if 'input_ext' in t])
            runs = (pc for pc, row in enumerate(rows) if row == RUN)
            for pc, t in zip(runs, tiles, strict=True):
                cfg = bytes.fromhex(t['config'])
                for offset, key, size in ((13, 'ia', 'input'), (16, 'oa', 'output')):
                    self.assertEqual(t[key], int.from_bytes(cfg[offset:offset+2], 'little')*16)
                    self.assertLessEqual(t[key]+t[size], 32768)
                op, addr, dst, n = rows[pc-1]
                self.assertEqual((op, dst, n), (257, DESC, 24))
                self.assertEqual(files['payload.bin'][addr:addr+n], cfg)
                if not (cfg[19] & 1 or 'input_ext' in t):
                    self.assertEqual(rows[pc-2], WAIT)
                    op, src, dst, size = rows[pc-3]
                    self.assertEqual((op, dst, src+size), (257, SHIFT, addr))
                    self.assertEqual((addr-1)//64, (addr+n-1)//64)

    def test_weights(self):
        for f in self.fixtures:
            name = f.row['name']
            baseline = {t['layer']: (t, page) for t, page in weights(self.before/name)}
            for tile, page in weights(self.after/name):
                ref, original = baseline[tile['layer']]
                cfg = bytes.fromhex(tile['config'])
                self.assertEqual(tile['weights'], len(page))
                if cfg[15] & 0x80 and tile['mode'] == 1:
                    # Remove each KWS row's fourth word and restore the old group pad.
                    for start in range(0, len(page), 16):
                        self.assertEqual(page[start+12:start+16], bytes(4))
                    restored = b''.join(page[j:j+12]+page[j+16:j+28]+page[j+32:j+44]+bytes(4)
                                        for j in range(0, len(page), 48))
                    self.assertEqual(restored, original)
                elif cfg[15] & 0x80:
                    # Compare each channel's complete VWW first-layer dot product.
                    def dots(pixels, kernel):
                        w = np.frombuffer(kernel, np.int8).reshape(-1, 28, 4).astype(np.int32)
                        return np.einsum('pq,gqc->pgc', pixels, w)
                    before = np.fromfile(self.before/name/'input.bin', np.int8)
                    before = before.reshape(-1, 7, 4, 4).transpose(0, 2, 1, 3).reshape(-1, 28)
                    memory = np.frombuffer(f.files['input.bin'], np.int8).reshape(-1, 4, 4)
                    groups = memory[5*np.arange(576)[:, None] + [0, 1, 2, 3, 4, 60, 61]]
                    pixels = groups.transpose(0, 2, 1, 3).reshape(-1, 28)
                    np.testing.assert_array_equal(dots(before, original), dots(pixels, page))
                elif tile['k'] != ref['k']:
                    width = len(original)//cfg[5]
                    self.assertEqual(page, b''.join(original[j:j+width]+bytes(8)
                                                    for j in range(0, len(original), width)))
                else:
                    self.assertEqual(page, original)

    def test_vww_input_lifetimes(self):
        # Replay the first nine operations at four-pixel granularity. Each
        # result block can overwrite its source immediately after the read.
        # Label each 16-byte group by logical layer, pixel block and channel.
        for kind in ('original', 'local'):
            tiles = read(self.after/f'{kind}-vww-pinned'/'tiles.json')[:13]
            sram = [None]*2048
            layers = list(dict.fromkeys(t['layer'] for t in tiles))
            for t in tiles:
                c = bytes.fromhex(t['config'])
                src, dest = t['ia']//16, t['oa']//16
                layer = layers.index(t['layer'])
                if layer == 0:
                    a, n = t['input_ext']//16, t['input']//16
                    sram[src:src+n] = range(a, a+n)
                for p in range(0, c[8]*c[9], 4):
                    if layer == 0:
                        for offset in (0, 1, 2, 3, 4, 60, 61):
                            self.assertEqual(sram[src+p//4*5+offset], (t['first']+p)//4*5+offset)
                    else:
                        first = t['first']//c[9]*c[1] - (1 if c[0] == 1 and c[1] == 1 else 0) + c[2]
                        size = 3 if c[0] == 1 else 1
                        y, x = divmod(p, c[9])
                        for dy in range(size):
                            row = y*c[1]+dy-c[2]
                            for col in range(x*c[1]-c[3], (x+3)*c[1]+size-c[3]):
                                if 0 <= row < c[6] and 0 <= col < c[7]:
                                    block = (row*c[7]+col)//4
                                    address = src+block*c[4]
                                    expected = first*(c[7]//4)+block
                                    self.assertEqual(sram[address:address+c[4]],
                                                     [(layer-1, expected, j) for j in range(c[4])])
                    out = dest+p//4*c[5]
                    sram[out:out+c[5]] = [(layer, (t['first']+p)//4, j) for j in range(c[5])]
