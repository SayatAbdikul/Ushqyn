"""Phase 9 compiler boundaries, board counter checks and regression gates."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase7.test_board import MockSerial
from tools.phase7.board import BurstTiledClient, load, load_fixtures
from tools.phase7.fixtures import CMD
from tools.phase7.release import read
from tools.phase9.board import execute
from tools.phase9.programs import RUN, WAIT, prepare, schedule
from tools.phase9.release import JOBS, RELEASE, check_reports
from tools.phase9.retention import placement, reuse_windows


class PlanningTest(unittest.TestCase):
    def test_shadow_page_and_fence(self):
        tile = dict(config='000000000101', weights=8)
        page = [(257, 64, 0x8000, 8), (257, 72, 0xa000, 32), (257, 104, 0xa800, 8)]
        store = (1, 0, 0, 16)
        def plan(rows):
            code = b''.join(CMD.pack(*r) for r in [*page, RUN, WAIT, store, *rows, RUN, WAIT])
            return list(CMD.iter_unpack(schedule(code, [tile, tile])))
        self.assertEqual(plan(page), [*page, RUN, *page, WAIT, store, RUN, WAIT])
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            plan(page[:2])
        with self.assertRaisesRegex(ValueError, 'mutable'):
            plan([(257, 8, 0x8000, 8), *page[1:]])

    def test_lifetime_and_partial_reload(self):
        parts = [(0, 1, 128, 192), (1, 2, 192, 256)]
        loads = [(2, 3, 160, 256)]
        occupied = [[(0, 32768)], [(0, 128)], [(0, 128)]]
        start, delta, live = placement(parts, loads, occupied)
        self.assertEqual(start, 1)
        self.assertEqual(delta+160, 128)
        self.assertEqual(live, [(1, 2, 192, 256), (2, 2, 160, 192)])
        occupied[2] = [(0, 32768)]
        self.assertIsNone(placement(parts, loads, occupied))

    def test_window_reuse_stops_at_overwrite(self):
        for addr, expected in [(32, 0), (48, 16), (64, 32)]:
            rows = [(257, 0, 0, 64), RUN, (257, 32, 0, 64)]
            tiles = [dict(ia=0, input_ext=0, input=64), {}, {}]
            occupied = [[(0, 64), (128, 144)], [(addr, addr+16)], [(0, 64), (128, 144)]]
            reuse_windows(rows, tiles, [(0, 0), (2, 2)], occupied)
            self.assertEqual(tiles[2].get('reused_input_bytes', 0), expected)
            self.assertEqual(rows[-1][3], 64-expected)


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.base = Path(cls.tmp.name)
        prepare(cls.base)
        cls.fixtures = load_fixtures(cls.base/'programs', fast=True)

    def test_relocation_and_inputs(self):
        for f in self.fixtures:
            name = f.row['name']
            old = self.base/'baseline/programs'/name
            before = read(old/'manifest.json')
            self.assertEqual(f.files['input.bin'], (old/'input.bin').read_bytes())
            delta = before['dma_bytes'] - f.row['dma_bytes']
            tiles = read(self.base/'programs'/name/'tiles.json')
            vww = f.row['model'] == 'vww'
            self.assertEqual(delta, 19328 if vww else 0)
            self.assertEqual(sum(t.get('strip_retained', False) for t in tiles), 4 if vww else 0)
            for tile in tiles:
                cfg = bytes.fromhex(tile['config'])
                for k, field in [(13, 'ia'), (16, 'oa')]:
                    self.assertEqual(int.from_bytes(cfg[k:k+2], 'little')*16, tile[field])
                self.assertLessEqual(tile['ia']+tile['input'], 32768)
                self.assertLessEqual(tile['oa']+tile['output'], 32768)

    def test_counter_and_poison_checks(self):
        fixture = self.fixtures[0]
        for no_overlap, fault in [(False, None), (True, None), (False, 'stale')]:
            with self.subTest(no_overlap=no_overlap, fault=fault):
                mock = MockSerial([fixture], fault=fault, fast=no_overlap)
                client = BurstTiledClient(mock)
                client.capabilities()
                load(client, fixture)
                if no_overlap or fault:
                    with self.assertRaisesRegex(ValueError, 'counters' if no_overlap else 'output'):
                        execute(client, fixture)
                else:
                    self.assertEqual(execute(client, fixture)['overlap_cycles'], 120)

    def test_release_gates(self):
        evidence = RELEASE/'validation'
        route = read(evidence/'route.json')
        for failure, message in [('timing', 'timing'), ('clock', 'clock'), ('overlap', 'overlap'),
                                 ('vww', '30%'), ('kws', '30%'), ('output', 'changed IO')]:
            with self.subTest(failure=failure):
                reports = {job: read(evidence/(job+'.json')) for job in JOBS}
                memory = reports['memory']
                trial = route.copy()
                if failure == 'timing':
                    trial['Setup'] = 1
                elif failure == 'clock':
                    memory['clock_hz'] = 54_000_000
                elif failure == 'overlap':
                    memory['results'][0]['overlap_cycles'] = 0
                elif failure == 'output':
                    memory['results'][0]['scores_hex'] = ''
                else:
                    # Both would meet the absolute goal, but miss the stretch goal.
                    for r in memory['results']:
                        if r['fixture'].startswith(f'original-{failure}-'):
                            r['elapsed_cycles'] = 110000 if failure == 'kws' else 255000
                with self.assertRaisesRegex(ValueError, message):
                    check_reports(trial, self.base, reports)
