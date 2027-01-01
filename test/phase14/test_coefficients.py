"""Spot-check the RTL bit slices and decode all compiled coefficients."""
from pathlib import Path
import struct
from unittest import TestCase

from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools.phase14.programs import pack_coefficients, prepare


class CoefficientTest(TestCase):
    @staticmethod
    def sample():
        biases = (-(1<<31), -(1<<30)+0x1ffffff, -(1<<25), (1<<25)-1)
        words = b''.join(struct.pack('<iI', b, m) for b, m in
                         zip(biases, (0, (1<<31)-1, 1, 123456789)))
        return ([(257, 0, 0xa000, 32), (257, 32, 0xa800, 8)],
                bytearray(words+bytes([0, 31, 32, 63])+bytes(12)))

    def verify(self, commands, payload):
        old = bytes(payload)
        transfers = commands.copy()
        pack_coefficients(commands, payload)
        self.assertEqual(commands, [r for r in transfers if r[0]!=257 or r[2]!=0xa800])
        untouched = payload.copy()
        count = 0
        for i, (op, src, dst, n) in enumerate(transfers):
            if op != 257 or dst != 0xa000:
                continue
            shifts = transfers[i+1][1]
            for c in range(n//8):
                lo, hi = struct.unpack_from('<II', payload, src+8*c)
                shift = (hi >> 31)*32 + (lo >> 27)
                if lo & 0x4000000:
                    b = 0x80000000 | ((lo & 0x2000000) << 5) | (lo & 0x1ffffff)
                else:
                    b = (0xfc000000 if lo & 0x2000000 else 0) | (lo & 0x3ffffff)
                self.assertEqual((b, hi & 0x7fffffff), struct.unpack_from('<II', old, src+8*c))
                self.assertEqual(shift, old[shifts+c//4*8+c%4])
                count += 1
            untouched[src:src+n] = old[src:src+n]
        self.assertEqual(untouched, old)
        return count

    def test_programs(self):
        counts = []

        def observe(commands, payload):
            counts.append(self.verify(commands, payload))

        with TemporaryDirectory() as tmp, patch('tools.phase14.programs.pack_coefficients', observe):
            prepare(Path(tmp))
        self.assertEqual(len(counts), 14)
        self.assertEqual(sum(counts), 12888)

    def test_boundaries_and_reuse(self):
        cmds, data = self.sample()
        self.assertEqual(self.verify(cmds*2, data), 8)

    def test_reject_bad_coefficients(self):
        for pos, value in [(0, struct.pack('<i', 1<<25)), (0, struct.pack('<i', -(1<<25)-1)),
                           (7, b'\x80'), (32, b'\x40'), (37, b'\x01')]:
            cmds, data = self.sample()
            data[pos:pos+len(value)] = value
            with self.assertRaisesRegex(ValueError, 'coefficient'):
                pack_coefficients(cmds, data)

    def test_alias_safety(self):
        for extra in [[(257, 8, 0x8000, 8)], [(1, 16, 0, 8)], [(257, 0, 0xa000, 32)],
                      [(257, 0, 0xa000, 32), (257, 40, 0xa800, 8)], [(257, 0, 0xa008, 8)]]:
            cmds, data = self.sample()
            cmds.extend(extra)
            before = (cmds.copy(), bytes(data))
            with self.assertRaisesRegex(ValueError, 'coefficient'):
                pack_coefficients(cmds, data)
            self.assertEqual((cmds, data), before)
