"""Check the release gates, including independent absolute and relative limits."""
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.phase7.board import load_fixtures
from tools.phase7.release import read, sha
from tools.phase11.programs import prepare
from tools.phase11.compare import HZ, input_references
from tools.phase11.board import screen
from tools.phase11.release import JOBS, RELEASE, check_reports, check_multipliers


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        prepare(cls.base)
        cls.ev = RELEASE/'validation'

    def test_baseline(self):
        previous = read(RELEASE.parent/'phase10/manifest.json')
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
        for model, cycles in [('kws', HZ*82//100000), ('vww', HZ*172//100000)]:
            with self.subTest(model=model):
                reports = {job: read(self.ev/(job+'.json')) for job in JOBS}
                for row in reports['memory']['results']:
                    if row['fixture'].startswith(f'original-{model}-'):
                        row['elapsed_cycles'] = cycles
                with self.assertRaisesRegex(ValueError, 'absolute latency goal'):
                    check_reports(read(self.ev/'route.json'), self.base, reports)

    def test_vww_stretch_regression(self):
        reports = {job: read(self.ev/(job+'.json')) for job in JOBS}
        for row in reports['memory']['results']:
            if row['fixture'].startswith('original-vww-'):
                row['elapsed_cycles'] = HZ*165//100000
        with self.assertRaisesRegex(ValueError, 'VWW reduction below 30%'):
            check_reports(read(self.ev/'route.json'), self.base, reports)

    def test_independent_objectives(self):
        report = read(self.ev/'comparison.json')
        self.assertTrue(report['goals_met'])
        for name, stats in report['models'].items():
            self.assertAlmostEqual(stats['stretch_ms'], 0.7 * stats['phase10']['total_ms'])
            self.assertEqual(stats['within_stretch'], stats['phase11']['total_ms'] <= stats['stretch_ms'])
            self.assertEqual(stats['within_goal'], stats['phase11']['total_ms'] <= stats['goal_ms'])
            self.assertEqual(stats['phase11']['clock_hz'], HZ)
        self.assertEqual(report['stretch_met'],
                         all(x['within_stretch'] for x in report['models'].values()))

    def test_wrong_logical_input(self):
        folder = self.base/'programs'
        old = read(RELEASE.parent/'phase10/validation/memory.json')['results']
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

    def test_board_means(self):
        fixtures = load_fixtures(self.base/'programs', fast=True)
        # Ignore local, stress and first runs, even if their times are much higher.
        seen = set()

        def execute(client, fixture):
            name = fixture.row['name']
            valid = name.startswith('original-') and name in seen
            seen.add(name)
            total = (0.79 if fixture.row['model'] == 'kws' else 1.71) if valid else 20.0
            return dict(total_ms=total, score_ms=total-0.01)

        with patch('tools.phase11.board.load'), patch('tools.phase11.board.execute', execute):
            stats = screen(None, fixtures, 2, StringIO())
        self.assertTrue(stats['kws']['within_goal'])
        self.assertFalse(stats['vww']['within_goal'])
        self.assertEqual(stats['kws']['timed_runs'], 10)
        self.assertEqual(stats['vww']['timed_runs'], 6)
        self.assertAlmostEqual(stats['vww']['mean_total_ms'], 1.71)
