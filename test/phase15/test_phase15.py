"""Check the compiler ABI, retained state, runtime errors and latency gates."""
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from tools.phase14.programs import prepare as previous
from tools.phase15 import board
from tools.phase15.compare import evaluate, targets
from tools.phase15.programs import (
    COMMAND, HALT, RUN, WAIT_ENGINE, check_retention, load_programs, prepare,
    remove_waits, validate,
)
from tools.phase15.release import RELEASE, read_reports


class Programs(TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.base = Path(tmp.name)
        previous(cls.base/'reference')
        cls.data = prepare(cls.base/'reference/programs', cls.base)
        cls.pinned = 'original-kws-pinned'

    def test_load_and_outputs(self):
        data = load_programs(self.base)
        self.assertEqual({k: len(v) for k, v in data.items()}, dict(cold=14, prime=10, warm=10))
        for mode, group in data.items():
            for name, f in group.items():
                self.assertLessEqual(f.row['command_bytes'], 4096)
                for key in ('input.bin', 'output.bin', 'probabilities.bin'):
                    self.assertEqual(f.files[key], (self.base/'reference/programs'/name/key).read_bytes())
                if name.startswith('local-'):
                    continue
                code = list(COMMAND.iter_unpack(f.files['commands.bin']))
                self.assertNotIn(WAIT_ENGINE, code)
                self.assertEqual(code.count(RUN), f.row['tile_count'])
                self.assertEqual(sum(op == 257 and n == 1024 and d < 32768
                                     for op, _, d, n in code), int(mode != 'warm'))

    def test_reject_changed_softmax_and_oversized_program(self):
        fixture = deepcopy(self.data['warm'][self.pinned])
        code = list(COMMAND.iter_unpack(fixture.files['commands.bin']))
        op, a, _, c = code[-4]
        code[-4] = op, a, 0, c
        fixture.files['commands.bin'] = b''.join(COMMAND.pack(*r) for r in code)
        with self.assertRaisesRegex(ValueError, 'command sequence'):
            validate(fixture, 'warm')
        fixture.files['commands.bin'] = bytes(4112)
        with self.assertRaisesRegex(ValueError, 'command RAM'):
            validate(fixture, 'warm')

    def test_wait_must_have_an_implicit_fence(self):
        with self.assertRaisesRegex(ValueError, 'unsafe engine wait'):
            remove_waits([WAIT_ENGINE, RUN, HALT])

    def test_incomplete_prefetch(self):
        prime = self.data['prime'][self.pinned]
        warm = deepcopy(self.data['warm'][self.pinned])
        code = list(COMMAND.iter_unpack(warm.files['commands.bin']))
        # A broken warm program can pass the first launch after a good
        # prime. It must also prepare every subsequent inference.
        last = max(i for i, cmd in enumerate(code) if cmd == RUN)
        code[last+1] = (257, 0, 32768, 8)
        warm.files['commands.bin'] = b''.join(COMMAND.pack(*r) for r in code)
        with self.assertRaisesRegex(ValueError, 'incomplete first layer'):
            check_retention(prime, warm)

    def test_comparison_rejects_missing_case_and_bad_timing(self):
        reports = read_reports(RELEASE/'validation')
        row = reports['memory']['results'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            evaluate(self.data, reports)
        row['final_write_hold_cycles'] = 0
        reports['memory']['results'].append(row)
        with self.assertRaisesRegex(ValueError, 'invalid timing'):
            evaluate(self.data, reports)

    def test_targets_include_softmax(self):
        self.assertFalse(targets('kws', dict(score_ms=0.397, total_ms=0.401))['within_goal'])
        self.assertTrue(targets('kws', dict(total_ms=0.395))['within_stretch'])
        self.assertTrue(targets('vww', dict(total_ms=0.920))['within_goal'])
        self.assertFalse(targets('vww', dict(total_ms=0.901))['within_stretch'])

    def test_priming_and_recovery(self):
        client = Mock()
        state = board.RetainedModel(client)
        warm = self.data['warm'][self.pinned]
        prime = self.data['prime'][self.pinned]
        client.read.return_value = warm.files['commands.bin']
        with patch.object(board, 'load') as load, patch.object(board, 'execute') as execute:
            with self.assertRaisesRegex(ValueError, 'requires priming'):
                state.infer(warm)
            state.prime(prime, warm)
            state.infer(self.data['warm']['original-kws-1'])
            load.assert_called_once_with(client, prime)
            client.write.assert_called_once_with(board.PROGRAM, warm.files['commands.bin'])
            execute.side_effect = TimeoutError('interrupted')
            with self.assertRaises(TimeoutError):
                state.infer(warm)
            with self.assertRaisesRegex(ValueError, 'requires priming'):
                state.infer(warm)
            execute.side_effect = None
            state.prime(prime, warm)
            with self.assertRaisesRegex(ValueError, 'requires priming'):
                state.infer(self.data['warm']['original-vww-pinned'])

    def test_board_screen_excludes_priming_and_stress(self):
        client = Mock()
        client.read.side_effect = [self.data['warm'][f'original-{m}-pinned'].files['commands.bin']
                                   for m in ('kws', 'vww')]

        def timing(_, fixture):
            extra = fixture.row.get('mode') == 'prime' or fixture.row['name'].endswith('-stress')
            return dict(elapsed_cycles=500 if extra else 100, score_cycles=70, engine_cycles=60,
                        dma_cycles=35, overlap_cycles=20)
        stream = StringIO()
        with patch.object(board, 'load'), patch.object(board, 'execute', side_effect=timing):
            results = board.screen(client, self.data, 2, stream)
        self.assertEqual(len(stream.getvalue().splitlines()), 34)
        for model, count in (('kws', 5), ('vww', 3)):
            self.assertEqual(results[model]['warm']['runs'], count*2)
            self.assertEqual(results[model]['cold']['runs'], count)
            self.assertEqual(results[model]['warm']['mean_cycles'], 100)
            self.assertEqual(results[model]['prime']['mean_cycles'], 500)
