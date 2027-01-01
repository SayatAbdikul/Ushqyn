"""Check the release gates, including independent absolute and relative limits."""
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.phase7.board import load_fixtures
from tools.phase7.release import read, sha
from tools.phase12.programs import prepare
from tools.phase12.compare import HZ, input_references
from tools.phase12.board import screen
from tools.phase12.release import JOBS, RELEASE, check_reports, check_multipliers


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        prepare(cls.base)
        cls.ev = RELEASE/'validation'

    def test_baseline(self):
        previous = read(RELEASE.parent/'phase11/manifest.json')
        self.assertEqual(sha(self.base/'baseline/programs/manifest.json'), previous['inventory_sha256'])
        self.assertEqual(previous['timer_hz'], 67_500_000)

    def test_routed_multipliers(self):
        check_multipliers(b'  --MULT9X9       | 64\n --MULT36X36 | 4\n')
        with self.assertRaisesRegex(ValueError, 'four routed'):
            check_multipliers(b'--MULT9X9 | 64\n--MULT36X36 | 2')
        for report in (b'', b'--MULT9X9 | 32', b'--MULT18X18 | 64'):
            with self.assertRaisesRegex(ValueError, '64 routed'):
                check_multipliers(report)

    def test_latency_limits(self):
        # Compare the reported achievement flags against the original
        # numerical targets independently of the compiler or the clock.
        report = read(self.ev/'comparison.json')
        self.assertEqual(report['goals_met'],
                         all(x['within_goal'] for x in report['models'].values()))
        self.assertEqual(report['stretch_met'],
                         all(x['within_stretch'] for x in report['models'].values()))
        for name, limit in [('kws', 0.40), ('vww', 0.85)]:
            stats = report['models'][name]
            before, after = stats['phase11'], stats['phase12']
            self.assertEqual(stats['goal_ms'], limit)
            self.assertAlmostEqual(stats['stretch_ms'], before['total_ms']/2)
            self.assertEqual(stats['within_stretch'], after['total_ms'] <= stats['stretch_ms'])
            self.assertEqual(stats['within_goal'], after['total_ms'] <= limit)
            self.assertEqual(after['clock_hz'], HZ)
            self.assertAlmostEqual(after['total_ms'], after['mean_cycles']*1000/HZ)
            self.assertLess(after['total_ms'], before['total_ms'])

    def test_wrong_logical_input(self):
        folder = self.base/'programs'
        old = read(RELEASE.parent/'phase11/validation/memory.json')['results']
        refs = {r['fixture']: r for r in old}
        refs['original-vww-pinned']['fixture_files']['input.bin'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'changed input'):
            input_references(folder, read(folder/'manifest.json'), refs)

    def test_corrupt_evidence(self):
        for key, message in [('setup', 'timing'), ('clock', 'clock'), ('beat', 'memory accounting'),
                             ('output', 'changed IO'), ('loopback', 'board client mismatch'),
                             ('control', 'memory model'),
                             ('probe', 'diagnostics'), ('tile', 'layer mismatch')]:
            with self.subTest(key=key):
                reports = {job: read(self.ev/(job+'.json')) for job in JOBS}
                route = read(self.ev/'route.json')
                memory = reports['memory']
                if key == 'setup':
                    route['Setup'] = 1
                elif key == 'clock':
                    memory['clock_hz'] = 54_000_000
                elif key == 'beat':
                    memory['results'][0]['read_responses'] -= 1
                elif key == 'output':
                    memory['results'][1]['scores_hex'] = ''
                elif key == 'loopback':
                    reports['diagnostics']['results'][0]['probabilities_hex'] = ''
                elif key == 'control':
                    reports['control']['single_line'] = False
                elif key == 'probe':
                    reports['diagnostics']['long_read']['checked_bytes'] = 0
                else:
                    reports['layers']['results'][0]['output_sha256'] = ''
                with self.assertRaisesRegex(ValueError, message):
                    check_reports(route, self.base, reports)

    def test_clock_pairing(self):
        from tools.phase12.compare import FALLBACK_HZ
        from tools.phase12.board import execute
        fallback = RELEASE/'fallback/validation'
        reports = {job: read(fallback/(job+'.json')) for job in JOBS}
        route = read(fallback/'route.json')
        with self.assertRaisesRegex(ValueError, 'clock'):
            check_reports(route, self.base, reports)
        result = check_reports(route, self.base, reports, FALLBACK_HZ)
        self.assertEqual(result, read(fallback/'comparison.json'))
        for hz in (HZ, FALLBACK_HZ):
            with patch('tools.phase12.board.launch', return_value=dict(
                    score_cycles=hz//2000, elapsed_cycles=hz//1000)):
                row = execute(None, None, hz)
                self.assertEqual((row['score_ms'], row['total_ms']), (0.5, 1.0))

    def test_board_means(self):
        fixtures = load_fixtures(self.base/'programs', fast=True)
        # Ignore local, stress and first runs, even if their times are much higher.
        seen = set()

        def execute(client, fixture, hz):
            self.assertEqual(hz, HZ)
            name = fixture.row['name']
            valid = name.startswith('original-') and name in seen
            seen.add(name)
            total = (0.39 if fixture.row['model'] == 'kws' else 1.71) if valid else 20.0
            return dict(total_ms=total, score_ms=total-0.01)

        with patch('tools.phase12.board.load'), patch('tools.phase12.board.execute', execute):
            stats = screen(None, fixtures, 2, StringIO())
        self.assertTrue(stats['kws']['within_goal'])
        self.assertFalse(stats['vww']['within_goal'])
        self.assertEqual(stats['kws']['timed_runs'], 10)
        self.assertEqual(stats['vww']['timed_runs'], 6)
        self.assertAlmostEqual(stats['vww']['mean_total_ms'], 1.71)
