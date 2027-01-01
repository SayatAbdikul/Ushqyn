"""Check the expanded weight rows and the dependencies of both VWW strips."""
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from tools.phase14.programs import (
    BIAS, CMD, DESC, WEIGHT, check_streams, group_parameters, prepare, read, repack, stream_rgb,
)


class WeightTest(TestCase):
    def test_rebased_outputs(self):
        rng = np.random.default_rng(1414)
        for k, oc in [(32,32), (32,64), (40,64), (64,60), (64,64), (60,108), (108,60), (60,32)]:
            with self.subTest(k=k, oc=oc):
                zero = 83 if k == 40 else -128
                w = rng.integers(-32, 33, (k,oc), dtype=np.int8)
                x = rng.integers(-128, 128, (60,k), dtype=np.int64)
                x[0] = zero
                params = rng.integers(-2048, 2048, (oc,2), dtype='<i4')
                raw = w.reshape(k,-1,4).transpose(1,0,2).tobytes()
                data, coeff, bound = repack(raw, params.tobytes(), k, oc, zero)
                self.assertEqual(len(data), k*((oc+63)//64)*64)
                rows = np.frombuffer(data, np.int8).reshape(-1,k,64)
                if oc == 32:
                    # Each eight-byte word has one copy for each pixel.
                    words = rows.reshape(k,8,2,4)
                    np.testing.assert_array_equal(words[:,:,0], words[:,:,1])
                    matrix = words[:,:,0].reshape(k,32)
                else:
                    matrix = rows.transpose(1,0,2).reshape(k,-1)
                    self.assertTrue(np.all(matrix[:,oc:] == 0))
                np.testing.assert_array_equal(w, matrix[:,:oc])
                q = np.frombuffer(coeff, '<i4').reshape(oc,2)
                np.testing.assert_array_equal(params[:,1], q[:,1])
                psum = (x-zero) @ matrix[:,:oc]
                self.assertLessEqual(np.abs(psum).max(), bound)
                np.testing.assert_array_equal(x@w + params[:,0], psum + q[:,0])

    def test_invalid_rows_and_overflow(self):
        with self.assertRaisesRegex(ValueError, 'sparse shape'):
            repack(bytes(64*32), bytes(256), 64, 32, -128)
        with self.assertRaisesRegex(ValueError, 'capacity'):
            repack(bytes(108*128), bytes(128*8), 108, 128, -128)
        with self.assertRaisesRegex(ValueError, 'sparse shape'):
            repack(bytes(64*28), bytes(28*8), 64, 28, -128)
        with self.assertRaisesRegex(ValueError, 'arithmetic range'):
            repack(bytes([128])*4096, bytes(512), 64, 64, -128)
        with self.assertRaisesRegex(ValueError, 'arithmetic range'):
            repack(bytes([1])*4096, struct.pack('<i', -(1 << 31))+bytes(508), 64, 64, -128)


class ProgramTest(TestCase):
    def test_parameter_lines(self):
        commands = [(257, 0, BIAS, 512), (257, 512, DESC, 24),
                    (257, 536, BIAS, 32), (257, 568, DESC, 24)]
        payload = bytearray(262144)
        payload[:592] = (bytes(range(256))*3)[:592]
        before = [payload[a:a+n] for _, a, _, n in commands]
        group_parameters(commands, payload)
        self.assertEqual(before, [payload[a:a+n] for _, a, _, n in commands])
        for bias, desc in zip(commands[::2], commands[1::2]):
            self.assertEqual(bias[1]+bias[3], desc[1])
            self.assertEqual(desc[1] % 64, 32)
        with self.assertRaisesRegex(ValueError, 'occupied parameter rows'):
            group_parameters(commands, payload)

    def test_intervening_barrier(self):
        run = (2, 0, 0x80000000, 0)
        desc = (257, 0x40000, DESC, 24)
        commands = [(257, 0, 4096, 16704), desc, (259, 0, 0, 0), *([run]*4),
                    (257, 16128, 12544, 12096), desc, run]
        with self.assertRaisesRegex(ValueError, 'strip order'):
            stream_rgb(commands)

    def test_compiled_schedules(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            inventory = prepare(base)
            self.assertEqual(len(inventory), 14)
            for meta in inventory:
                name = meta['name']
                folder = base/'programs'/name
                entries = list(CMD.iter_unpack((folder/'commands.bin').read_bytes()))
                self.assertEqual(meta['source']['phase'], 14)
                self.assertLessEqual(len(entries), 256)
                self.assertEqual(entries[-1], (0, 0, 0, 0))
                tiles = read(folder/'tiles.json')
                for tile in tiles:
                    cfg = bytes.fromhex(tile['config'])
                    self.assertFalse(cfg[19] & 64)
                    if tile.get('sparse'):
                        self.assertEqual(tile['single_pixel'], cfg[5] > 8)
                        self.assertEqual(cfg[19], 128)
                if meta['model'] == 'vww':
                    runs = [i for i, cmd in enumerate(entries) if cmd[0] == 2]
                    for i, row in [(0, (257, 0, 4096, 16704)), (4, (257, 16128, 12544, 12096))]:
                        self.assertEqual(entries[runs[i]-2][2:], (DESC, 24))
                        self.assertEqual(entries[runs[i]-1], row)
                    bad = bytearray.fromhex(tiles[0]['config'])
                    bad[15] ^= 16
                    with self.assertRaisesRegex(ValueError, 'unsafe RGB overlap'):
                        check_streams(entries, [dict(tiles[0], config=bad.hex()), *tiles[1:]])
                if name == 'original-vww-pinned':
                    # Load both alternating pages. The tile 16 suffix
                    # must survive the intervening depthwise transfer.
                    def transfers(directory):
                        payload = (directory/'payload.bin').read_bytes()
                        return [payload[a:a+n] for op, a, dst, n in
                                CMD.iter_unpack((directory/'commands.bin').read_bytes())
                                if op == 257 and dst == WEIGHT]
                    old = transfers(base/'baseline/programs'/name)
                    new = transfers(folder)
                    self.assertEqual([len(new[i]) for i in (10,14,16,18,20)],
                                     [2048,7680,4096,6912,3840])
                    pages = [bytearray(8192), bytearray(8192)]
                    for i, data in enumerate(new):
                        page = pages[i % 2]
                        page[:len(data)] = data
                        if tiles[i].get('sparse'):
                            k, oc = tiles[i]['k'], bytes.fromhex(tiles[i]['config'])[5]*4
                            packed, _, _ = repack(old[i], bytes(8*oc), k, oc, -128)
                            self.assertEqual(page[:len(packed)], packed)
