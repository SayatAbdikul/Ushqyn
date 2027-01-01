"""Independent checks for compact inputs and output-block packing."""
from unittest import TestCase
import numpy as np

from tools.phase7.pack_input import pack_input as legacy
from tools.phase12.layout import pack_input as old_input
from tools.phase13.layout import expand_kws, expand_rgb, kws_rows, pack_input
from tools.phase13.programs import repack


class InputTest(TestCase):
    def test_kws_borders(self):
        x = np.arange(490, dtype=np.uint8).reshape(49, 10)
        data = pack_input(x.tobytes(), 'kws')
        rows = np.frombuffer(data, np.uint8).reshape(58, 16)
        self.assertTrue(np.array_equal(rows[4:53,1:11], x))
        self.assertTrue(np.all(rows[:,[0,11]] == 83))
        self.assertTrue(np.all(rows[:4,:12] == 83))
        self.assertTrue(np.all(rows[53:,:12] == 83))
        self.assertTrue(np.array_equal(rows[:-2,12:], rows[2:,:4]))
        self.assertEqual(expand_kws(data), legacy(x.tobytes(), 'kws'))
        self.assertEqual(pack_input(x.tobytes(), 'kws', 'local'),
                         legacy(x.tobytes(), 'kws', 'local'))

    def test_reject_inconsistent_kws(self):
        x = bytearray(legacy(bytes(490), 'kws'))
        x[16*4+3] ^= 1
        with self.assertRaisesRegex(ValueError, 'overlap'):
            kws_rows(x)
        compact = bytearray(pack_input(bytes(490), 'kws'))
        compact[12] ^= 1
        with self.assertRaisesRegex(ValueError, 'border'):
            expand_kws(compact)

    def test_all_rgb_banks_and_boundaries(self):
        rng = np.random.default_rng(1300)
        for kind in ('original','local'):
            for _ in range(4):
                x = rng.integers(0, 256, (96,96,3), dtype=np.uint8)
                raw = (x if kind=='original' else x.transpose(2,0,1)).tobytes()
                data = pack_input(raw,'vww',kind)
                self.assertEqual(expand_rgb(data), old_input(raw,'vww',kind))
                vectors = np.frombuffer(data,np.uint8).reshape(49,12,3,4,4)
                self.assertTrue(np.all(vectors[48]==128))
                for y in range(96):
                    for col in range(0,96,2):
                        block = vectors[y//2, col//8]
                        p = col//2%4
                        even = block[y%2, p ^ (2*(y%2))]
                        odd = block[2, (2 if y%2==0 else 0)+p//2]
                        self.assertEqual(bytes(even[:3]), x[y,col].tobytes())
                        self.assertEqual(bytes([even[3], *odd[(p%2)*2:(p%2)*2+2]]),
                                         x[y,col+1].tobytes())

    def test_reject_corrupt_rgb_border(self):
        data = bytearray(pack_input(bytes(27648),'vww'))
        data[-1] ^= 1
        with self.assertRaisesRegex(ValueError, 'border'):
            expand_rgb(data)


class WeightTest(TestCase):
    def test_unaligned_outputs_and_signed_zero(self):
        rng = np.random.default_rng(1337)
        for k,oc in [(32,32),(32,64),(40,64),(64,60),(64,64),(60,108),(108,60),(60,32)]:
            zero = 83 if k==40 else -128
            w = rng.integers(-32,33,(k,oc),dtype=np.int8)
            x = rng.integers(-128,128,(60,k),dtype=np.int64)
            x[0] = zero
            params = rng.integers(-2048,2048,(oc,2),dtype='<i4')
            packed = w.reshape(k,-1,4).transpose(1,0,2).tobytes()
            out, coeff, bound = repack(packed, params.tobytes(), k, oc, zero)
            z = np.frombuffer(out,np.int8).reshape(-1,k,32).transpose(1,0,2).reshape(k,-1)
            q = np.frombuffer(coeff,'<i4').reshape(oc,2)
            self.assertTrue(np.all(z[:,oc:]==0))
            self.assertTrue(np.array_equal(params[:,1],q[:,1]))
            psum = (x-zero) @ z[:,:oc]
            self.assertLessEqual(np.abs(psum).max(),bound)
            self.assertTrue(np.array_equal(x@w+params[:,0],psum+q[:,0]))

    def test_page_overflow(self):
        with self.assertRaisesRegex(ValueError, 'capacity'):
            repack(bytes(108*128), bytes(128*8), 108, 128, -128)
