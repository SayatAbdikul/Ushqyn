"""Tests for the pool transformation and the matched latency gate."""
from pathlib import Path
import tempfile
import unittest

from tools.phase7.fixtures import CMD
from tools.phase7.release import read
from tools.phase8.programs import broadcast_pool, prepare
from tools.phase8.release import JOBS, RELEASE, check_reports


def pool(k, *, alias=False):
    weights = (b'\x01'*(4*k) + bytes(4*(k%2))) * 2
    cfg = bytes([2, 1, 0, 0, 2, 2, 1, k, 1, 1, k]) + bytes(13)
    plan = [dict(mode=2, config=cfg.hex(), weights=len(weights), k=k)]
    rows = [(257, 0, 0x8000, len(weights)), (257, len(weights), 0xc000, 24)]
    if alias:
        rows.append((257, 8, 0xa000, 8))
    rows.append((2, 0, 0x80000000, 0))
    return b''.join(CMD.pack(*r) for r in rows), weights + cfg, plan


class PoolTest(unittest.TestCase):
    def test_odd_and_even(self):
        for k in (1, 8, 9, 125):
            with self.subTest(k=k):
                code, data, plan = pool(k)
                new, packed = broadcast_pool(code, data, plan)
                weight, cfg, run = CMD.iter_unpack(new)
                self.assertEqual(weight, (257, 0, 0x8000, 8))
                self.assertEqual(cfg, (257, 8, 0xc000, 24))
                self.assertEqual(packed[:8], data[:8])
                self.assertEqual(packed[8:], bytes.fromhex(plan[0]['config']))
                self.assertEqual(packed[8+15], 1)
                self.assertEqual(run, (2, 0, 0x80000000, 0))

    def test_nonuniform_and_aliased_tables(self):
        code, data, plan = pool(9)
        with self.assertRaisesRegex(ValueError, 'all-ones'):
            broadcast_pool(code, data[:40] + b'\x02' + data[41:], plan)
        with self.assertRaisesRegex(ValueError, 'alias'):
            broadcast_pool(*pool(9, alias=True))


class GateTest(unittest.TestCase):
    def test_clock_input_and_latency_regressions(self):
        ev = RELEASE/'validation'
        route = read(ev/'route.json')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            prepare(work)
            for bad, reason in [('clock', 'clock'), ('input', 'fixture'), ('time', '30%')]:
                with self.subTest(bad=bad):
                    reports = {k: read(ev/(k+'.json')) for k in JOBS}
                    memory = reports['memory']
                    if bad == 'clock':
                        memory['clock_hz'] = 60_000_000
                    elif bad == 'input':
                        memory['results'][0]['fixture_files']['input.bin'] = 'wrong'
                    else:
                        # KWS still beats TinyNPU but misses Phase 8's tighter target.
                        for row in memory['results']:
                            if row['fixture'].startswith('original-kws-'):
                                row['elapsed_cycles'] += 30_000
                    with self.assertRaisesRegex(ValueError, reason):
                        check_reports(route, work, reports)
