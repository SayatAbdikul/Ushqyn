"""Independent tests for the paired, queue-compacted pointwise datapath."""
from pathlib import Path
import random
import struct
import subprocess
from tempfile import TemporaryDirectory
import unittest

from tools.phase12.sparse import repack, sparse_beats, vertical_position

ROOT = Path(__file__).resolve().parents[2]


def pack_tensor(rows):
    return bytes(rows[p][c] & 255 for i in range(0, 128, 4)
                 for g in range(0, 64, 4) for p in range(i, i+4) for c in range(g, g+4))


def vectors(case):
    """Compute the dense result without using the compiler's rebased weights."""
    rng = random.Random(145+case)
    activations = [[-128]*64 for _ in range(128)]
    for p in range(128):
        for c in range(64):
            if (case == 1 or (case == 2 and c % 4 == p % 4) or
                    (case == 3 and rng.randrange(8) > p % 7)):
                activations[p][c] = rng.randrange(-127, 128)
            if p >= 125:  # Poison every unused pixel.
                activations[p][c] = 127
    inputs = pack_tensor(activations)
    w = [[rng.randrange(-12, 13) for _ in range(64)] for _ in range(64)]
    w[0][0:2] = [-128, 127]
    weights = bytes(w[o][k] & 255 for g in range(0, 64, 4)
                    for k in range(64) for o in range(g, g+4))
    bias = [rng.randrange(-3000, 3001) for _ in range(64)]
    scales = [1+o % 3 for o in range(64)]
    shifts = [6+o % 4 for o in range(64)]
    coefficients = b''.join(struct.pack('<ii', b, m) for b, m in zip(bias, scales))
    quant = b''.join(bytes(shifts[i:i+4])+bytes(4) for i in range(0, 64, 4))
    weights, coefficients, _ = repack(weights, coefficients)
    values = []
    for p in range(128):
        row = []
        for o in range(64):
            x = activations[p] if p < 125 else [-128]*64
            n = (sum(a*b for a, b in zip(x, w[o]))+bias[o])*scales[o]
            v = (abs(n)+(1 << (shifts[o]-1))) >> shifts[o]
            row.append(min(127, max(-128, -v if n < 0 else v)))
        values.append(row)
    vertical = case in (2, 3)
    beats = sparse_beats(inputs, vertical=vertical)
    if vertical:
        reordered = [None]*128
        for i, row in enumerate(activations):
            reordered[vertical_position(i)] = row
        inputs = pack_tensor(reordered)
    return inputs+weights+coefficients+quant+pack_tensor(values)+struct.pack('<Q', beats)


class SparseTest(unittest.TestCase):
    def test_bounds(self):
        with self.assertRaisesRegex(ValueError, 'accumulator overflow'):
            repack(bytes([128])*4096, bytes(512))
        with self.assertRaisesRegex(ValueError, 'bias overflow'):
            repack(bytes([1])*4096, struct.pack('<i', -(1 << 31))+bytes(508))
        with self.assertRaisesRegex(ValueError, 'page length'):
            repack(bytes(4095), bytes(512))

    def test_lane_occupancy(self):
        self.assertEqual(sparse_beats(bytes([128])*8192), 2048)
        self.assertEqual(sparse_beats(bytes(8192)), 63*16*8+32)
        # With one full lane, three empty lanes cannot retire a group earlier.
        self.assertEqual(sparse_beats(bytes([0, 128, 128, 128])*2048), 63*16*8+32)

    def test_vertical(self):
        permutation = [vertical_position(i) for i in range(128)]
        self.assertEqual(sorted(permutation), list(range(128)))
        self.assertEqual(permutation[125:], [125, 126, 127])
        for start in range(0, 128, 32):
            for base in (start, start+10, start+20):
                for i in range(base, base+5):
                    self.assertEqual(permutation[i]+1, permutation[i+5])

    def test_sparse_engine(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            records = b''.join(vectors(case) for case in range(4))
            (path/'vectors.hex').write_text(''.join(f'{word:016x}\n' for word, in
                                                     struct.iter_unpack('<Q', records)))
            sources = ['rtl/phase12/fast_engine.sv', 'rtl/phase12/pipeline/banks.sv',
                       'rtl/phase12/pipeline/issue.sv', 'rtl/phase12/array.sv',
                       'rtl/phase12/sparse.sv', 'rtl/phase12/post.sv', 'test/phase12/sparse_tb.sv']
            subprocess.run(['verilator', '--binary', '--assert', '-j', '3',
                            '--top-module', 'sparse_tb', *(ROOT/s for s in sources)],
                           cwd=path, check=True, stdout=subprocess.DEVNULL)
            subprocess.run([path/'obj_dir/Vsparse_tb'], cwd=path, check=True)


if __name__ == '__main__':
    unittest.main()
