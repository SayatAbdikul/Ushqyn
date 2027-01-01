"""Check all VWW depthwise edge reads against ordinary 3x3 windows."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.phase7.release import read
from tools.phase12.depthwise import row_schedule
from tools.phase12.programs import prepare


class DepthwiseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            prepare(root, sparse=False, depthwise=True)
            cls.plan = read(root/'programs/original-vww-pinned/tiles.json')
            cls.original = read(root/'baseline/programs/original-vww-pinned/tiles.json')

    def test_reject_mismatched_layout(self):
        for index, field in ((0, 9), (1, 3), (2, 15), (3, 2)):
            with self.subTest(index=index):
                tile = self.original[index].copy()
                cfg = bytearray.fromhex(tile['config'])
                cfg[field] ^= 1 if field != 15 else 16
                weights = (257, 0, 0x8000, tile['weights'])
                with self.assertRaisesRegex(ValueError, 'invalid VWW'):
                    row_schedule(index, tile, cfg, weights, b'', None)

    def test_edge_schedule(self):
        # Edges contain coordinates here. A stale value and a padding
        # value must be distinct, including at the start of a new row.
        stale = object()
        hits = [0, 0, 0]
        savings = 0
        for i, tile in enumerate(self.plan):
            c = bytes.fromhex(tile['config'])
            if c[0] != 1 or not c[15] & 128:
                continue
            _, stride, top, left, groups, _, ih, iw, oh, ow = c[:10]
            code = (c[15] >> 1) & 7
            self.assertEqual((bytes.fromhex(self.plan[i-1]['config'])[15] >> 4) & 7, code)
            # The second 48-wide strip reuses the last three rows from
            # the first strip. Both producers must use the same layout.
            if i == 5:
                self.assertEqual((bytes.fromhex(self.plan[0]['config'])[15] >> 4) & 7, code)
            base = int.from_bytes(c[13:15], 'little')
            self.assertEqual((iw % 4, ow % 4), (0, 0))

            def coordinate(y, x):
                return (y, x) if 0 <= y < ih and 0 <= x < iw else None

            def read_beat(coords, group):
                samples = [coordinate(y, x) for y, x in coords]
                used = set()
                for sample in samples:
                    if sample is None:
                        continue
                    y, x = sample
                    row = base + ((y*iw+x)//4)*groups + group
                    self.assertLess(row, 2048)
                    shift = {2: 2, 4: 3, 3: 3, 5: 4}[code]
                    bank = (x % 4) ^ ((row >> shift) & (3 if stride == 1 else 1))
                    self.assertNotIn(bank, used)
                    used.add(bank)
                return samples

            for oy in range(oh):
                cache = [[stale]*3 for _ in range(groups)]
                for ox in range(0, ow, 4):
                    y, x = oy*stride-top, ox*stride-left
                    for g in range(groups):
                        if stride == 1:
                            halo = read_beat([(y+j, x+5) for j in range(3)], g)
                        for j in range(3):
                            def column(tap):
                                return read_beat([(y+j, x+p*stride+tap) for p in range(4)], g)
                            centers = column(1)
                            if stride == 1:
                                right = [*centers[1:], halo[j]]
                                edge = cache[g][j] if ox else None
                                cache[g][j] = centers[3]
                            else:
                                edge = cache[g][j] if ox else column(0)[0]
                                right = column(2)
                                cache[g][j] = right[3]
                            lefts = [edge, *(centers if stride == 1 else right)[:3]]
                            for p in range(4):
                                expected = [coordinate(y+j, x+stride*p+t) for t in range(3)]
                                self.assertEqual([lefts[p], centers[p], right[p]], expected)
                        hits[stride] += 1
                        savings += 2 if stride == 1 else 3 if ox else 0
        self.assertEqual((hits[1], hits[2], savings), (2904, 864, 7824))
