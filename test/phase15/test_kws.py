"""Guard the sparse tails and the fixed stem padding on original KWS."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.phase7.pack_input import pack_input
from tools.phase13.layout import kws_rows
from tools.phase14.programs import CMD, DESC, KWS, prepare, read
from tools.phase15.kws import INPUT_BASE, WARM_BYTES, optimize, trim_warm_input


class KeywordSchedule(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        prepare(Path(tmp.name))
        cls.src = Path(tmp.name)/'programs'/'original-kws-pinned'

    def setUp(self):
        self.code = list(CMD.iter_unpack((self.src/'commands.bin').read_bytes()))
        self.payload = bytearray((self.src/'payload.bin').read_bytes())
        self.tiles = read(self.src/'tiles.json')
        self.desc = [a for op, a, d, n in self.code if op == 257 and d == DESC]

    def test_sparse_pair_count(self):
        before = self.payload.copy()
        info = optimize(self.code, self.payload, self.tiles, repeated=False)
        self.assertEqual(info['omitted_padding_pixels'], 10)
        self.assertEqual(info['retained_input_padding_bytes'], 0)
        self.assertEqual(self.code[0], (257, 0, 0, 928))
        for i in KWS:
            tile = self.tiles[i]
            addr = self.desc[i]
            before[addr+20] = 62
            self.assertEqual(tile['config'], before[addr:addr+24].hex())
            self.assertEqual(tile['output'], 8192)
            self.assertEqual(tile['raw_bytes'], 126*64)
        self.assertEqual(self.payload, before)

    def test_retain_only_static_bytes(self):
        info = optimize(self.code, self.payload, self.tiles, repeated=True)
        self.assertEqual(info['retained_input_padding_bytes'], 80)
        self.assertEqual(self.code[0], (257, 0, INPUT_BASE, 928))
        cfg = bytes.fromhex(self.tiles[0]['config'])
        self.assertEqual(cfg, self.payload[self.desc[0]:self.desc[0]+24])
        self.assertEqual(int.from_bytes(cfg[13:15], 'little') * 16, INPUT_BASE)
        # Changing all features between runs must reconstruct the entire input.
        old = kws_rows(pack_input(bytes([0x80])*490, 'kws'))
        new = kws_rows(pack_input(bytes([0x7f])*490, 'kws'))
        trim_warm_input(self.code, new)
        self.assertEqual(self.code[0], (257, 0, INPUT_BASE, WARM_BYTES))
        self.assertEqual(new[:WARM_BYTES] + old[WARM_BYTES:], new)
        self.assertNotEqual(old[WARM_BYTES-8:WARM_BYTES], new[WARM_BYTES-8:WARM_BYTES])

    def test_reject_unprepared_or_bad_padding(self):
        data = (self.src/'input.bin').read_bytes()
        with self.assertRaisesRegex(ValueError, 'primed KWS input'):
            trim_warm_input(self.code, data)
        optimize(self.code, self.payload, self.tiles, repeated=True)
        with self.assertRaisesRegex(ValueError, 'KWS input padding'):
            trim_warm_input(self.code, data[:-1]+bytes(1))

    def test_reject_modified_pool_mask_before_any_rewrite(self):
        addr = self.desc[9]
        self.payload[addr+10] = 127
        self.tiles[9]['config'] = self.payload[addr:addr+24].hex()
        before = self.payload.copy()
        with self.assertRaisesRegex(ValueError, 'tail consumer'):
            optimize(self.code, self.payload, self.tiles, repeated=True)
        self.assertEqual(before, self.payload)
        self.assertEqual(self.code[0], (257, 0, 0, 928))

    def test_reject_aliases(self):
        self.code.insert(1, (257, self.desc[2]+16, 32768, 8))
        with self.assertRaisesRegex(ValueError, 'shared KWS descriptor'):
            optimize(self.code, self.payload, self.tiles, repeated=False)
        self.code[1] = (257, 16, INPUT_BASE+WARM_BYTES, 8)
        with self.assertRaisesRegex(ValueError, 'unsafe KWS input retention'):
            optimize(self.code, self.payload, self.tiles, repeated=True)

    def test_reject_overwritten_stem_padding(self):
        addr = self.desc[-1]
        target = INPUT_BASE + WARM_BYTES
        self.payload[addr+16:addr+18] = (target//16).to_bytes(2, 'little')
        self.tiles[-1].update(config=self.payload[addr:addr+24].hex(), oa=target)
        with self.assertRaisesRegex(ValueError, 'output overlaps retained data'):
            optimize(self.code, self.payload, self.tiles, repeated=True)
