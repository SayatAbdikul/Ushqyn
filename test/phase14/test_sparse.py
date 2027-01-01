"""Check every sparse issue against logical tensor coordinates."""
from pathlib import Path
import random
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]


def fixture(channels, pixels, blocks, single, kind, pattern):
    rng = random.Random(2027+channels+pixels)
    stem = kind == 'stem'
    kws = stem or kind == 'kws'
    zero = 83 if stem else -128

    def sample(c):
        # Use actual signed INT8 extremes and a nonzero poisoned tail.
        if pattern == 'zero' or (pattern == 'lane' and c % 4 != 2):
            return zero
        if pattern == 'random' and rng.randrange(5) < 3:
            return zero
        return rng.choice((-128 if stem else -127, 127, -1, 0, 1))

    if stem:
        # The KWS filter has ten rows, four columns and stride two.
        matrix = [[sample(c) for c in range(12)] for _ in range(58)]
        ram = [row + (matrix[r+2][:4] if r < 56 else [127]*4)
               for r, row in enumerate(matrix)]
        data = [[matrix[2*(p//5)+k//4][2*(p%5)+k%4]
                 for k in range(channels)] for p in range(125)]
    else:
        data = [[127 if kws and p >= 125 else sample(c) for c in range(channels)]
                for p in range(pixels)]
        ram = [[data[i][j] for i in range(p, p+4) for j in range(c, c+4)]
               for p in range(0, pixels, 4) for c in range(0, channels, 4)]

    def value(pixel, channel):
        return 0 if kws and pixel >= 125 else (data[pixel][channel]-zero) & 511

    beats = []
    for p in range(0, pixels, 1 if single else 2):
        entries = []
        for lane in range(4):
            for c in range(lane, channels, 4):
                a = value(p, c)
                b = value(p if single else p+1, c)
                if a or b:
                    entries.append((c, a | b << 9))
        # A completely empty list must still drain the output pipeline.
        entries.extend([(-1, 0)] * max(0, 16-len(entries)))
        for block in range(blocks):
            for j, (channel, x) in enumerate(entries):
                row = channel + block*channels if channel >= 0 else -1
                beats.append(f'{row} {x} {int(j == 0)} {int(j == len(entries)-1)}')
    fields = (channels, pixels, blocks, int(single), int(kws), int(stem), len(ram), len(beats))
    rows = [bytes(v & 255 for v in reversed(row)).hex() for row in ram]
    return '\n'.join([' '.join(map(str, fields)), *rows, *beats])+'\n'


class SparseTest(unittest.TestCase):
    def test_rows(self):
        cases = [(40, 128, 1, True, 'stem', 'random'),
                 (40, 128, 2, False, 'stem', 'random'),
                 (32, 576, 1, False, 'vww', 'random'),
                 (60, 36, 2, True, 'vww', 'random'),
                 (108, 36, 1, True, 'vww', 'full'),
                 (108, 36, 1, True, 'vww', 'zero'),
                 (4, 4, 1, True, 'vww', 'random'),
                 (60, 36, 4, False, 'vww', 'lane')]
        for single in (False, True):
            cases += [(64 if single else 60, 128, 1 if single else 2, single, 'kws', pattern)
                      for pattern in ('zero', 'full', 'lane', 'random')]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with (path/'cases.txt').open('w') as out:
                print(len(cases), file=out)
                for args in cases:
                    out.write(fixture(*args))
            subprocess.run(['verilator', '--binary', '--assert', '-j', '3',
                            '--top-module', 'sparse_tb', ROOT/'rtl/phase14/short_rows.sv',
                            ROOT/'test/phase14/sparse_tb.sv'],
                           cwd=path, check=True, stdout=subprocess.DEVNULL)
            subprocess.run([path/'obj_dir/Vsparse_tb'], cwd=path, check=True)


if __name__ == '__main__':
    unittest.main()
