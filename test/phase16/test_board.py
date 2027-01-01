"""Phase 16 board protocol tests with a memory-backed client and no physical UART."""
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from compiler.phase16.api import compile_model
from compiler.phase16.emit import write_fixture
from compiler.phase16.reference import probabilities
from tools.phase7.board import MARK, RESET
from tools.phase16 import board
from tools.phase16.models import load_examples, model_path
from tools.phase16.simulate import fixture


class Device:
    """Model register transactions. A launch supplies only the expected outputs."""
    def __init__(self, paths, fault=None):
        self.fixtures = [fixture(p) for p in paths]
        self.fault = fault
        self.resets = self.uploads = self.launches = self.programs = 0
        self.memory = bytearray(max(len(f.files['payload.bin']) for f in self.fixtures) + 512)
        self.commands = b''
        self.score = 0
        self.status = dict(busy=False, error=0, protocol_errors=0)

    def exchange(self, op):
        assert op == RESET
        self.resets += 1
        self.commands = b''
        self.score = int(self.fault == 'reset')

    def wait_idle(self, timeout):
        return self.status

    def read_external(self, at, n):
        return bytes(self.memory[at:at + n])

    def write_external(self, at, data):
        if not at and data == self.fixtures[self.launches].files['payload.bin']:
            self.uploads += 1
        self.memory[at:at + len(data)] = data

    def read(self, at, n):
        if at == MARK:
            return b'SMX1' + struct.pack('<I', self.score)
        if at == board.PROGRAM:
            if self.launches and self.fault == 'warm-program':
                return bytes(n)
            if self.launches and self.fault == 'lost-state':
                self.score = 0
            return self.commands[:n]
        assert at == board.SEQ and n == 32
        return self.regs

    def write(self, at, data):
        if at == board.PROGRAM:
            self.commands = data
            self.programs += 1
            return
        if at == board.SEQ + 28:
            assert data == bytes(2)
            return
        assert at == board.SEQ and data == b'\x01'
        f = self.fixtures[self.launches]
        self.launches += 1
        assert f.files['commands.bin'] == self.commands
        assert self.read_external(0, f.row['input_bytes']) == f.files['input.bin']
        if self.fault == 'timeout':
            raise TimeoutError('interrupted launch')
        if self.fault == 'protocol':
            self.status['protocol_errors'] = 1
        self.score = 201
        elapsed = 200 if self.fault == 'counters' else 210
        self.regs = bytes(4) + b'SEQ4' + struct.pack(
            '<6I', elapsed, 130, 95, 25, f.row['command_count'] - 1, 0)
        for filename, key in [('output.bin', 'output_ext'), ('probabilities.bin', 'probability_ext')]:
            if filename in f.files:
                output = f.files[filename]
                addr = f.row[key]
                assert self.read_external(addr, len(output)) == bytes(v ^ 255 for v in output)
                if self.fault != filename:
                    self.memory[addr:addr + len(output)] = output


class BoardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.series = {}
        cls.graph = {}
        for name in ('sonar', 'optdigits'):
            g, b, _ = compile_model(model_path(name), runs='stream')
            cls.graph[name] = g
            xs, _, _ = load_examples(name, limit=4)
            paths = []
            for i, mode in enumerate(('prime', 'warm', 'warm', 'cold')):
                folder = Path(temp.name) / name / str(i)
                paths.append(write_fixture(folder, g, b, mode, xs[i].tobytes()))
            cls.series[name] = paths

    def transact(self, device, paths, session=True):
        uart = MagicMock()
        with patch.dict(sys.modules, {'serial': uart}), \
                patch.object(board, 'BurstTiledClient', return_value=device), \
                patch.object(board, 'preflight') as preflight:
            rows = board.run(paths, port='test-port', session=session)
            uart.Serial.assert_called_once_with('test-port', 750000, timeout=5, write_timeout=5)
            preflight.assert_called_once_with(device)
            return rows

    def test_offline_never_opens_uart_or_fabricates_counters(self):
        uart = MagicMock()
        with patch.dict(sys.modules, {'serial': uart}):
            rows = board.run(self.series['sonar'][:3], session=True)
        uart.Serial.assert_not_called()
        self.assertEqual([r['mode'] for r in rows], ['prime', 'warm', 'warm'])
        self.assertEqual([r['program_upload'] for r in rows], [True, True, False])
        self.assertTrue(all(not r['physical_board'] and 'elapsed_cycles' not in r for r in rows))

    def test_incompatible_inputs_rejected_before_io(self):
        a, b = self.series['sonar'], self.series['optdigits']
        uart = MagicMock()
        with patch.dict(sys.modules, {'serial': uart}):
            for paths, session in [([a[1]], False), ([a[1]], True), ([a[3], a[1]], True),
                                   ([a[0], a[3]], True), ([a[0], b[1]], True)]:
                with self.subTest(paths=paths), self.assertRaises(ValueError):
                    board.run(paths, port='test-port', session=session)
        uart.Serial.assert_not_called()

    def test_both_softmax_paths_and_elapsed_times(self):
        for name, fixtures in self.series.items():
            with self.subTest(name=name):
                paths = fixtures[:3]
                device = Device(paths)
                rows = self.transact(device, paths)
                self.assertEqual((device.resets, device.uploads, device.programs, device.launches),
                                 (1, 1, 2, 3))
                for row, f in zip(rows, device.fixtures, strict=True):
                    self.assertEqual(row['hardware_softmax'], name == 'sonar')
                    self.assertEqual(row['scores_hex'], f.files['output.bin'].hex())
                    expected = probabilities(self.graph[name], f.files['output.bin'])
                    self.assertEqual(row['probabilities_hex'], expected.hex())
                    self.assertEqual(row['score_cycles'], 201)
                    self.assertEqual(row['elapsed_cycles'], 210)
                    self.assertAlmostEqual(row['score_ms'], 201 / 72000)
                    self.assertAlmostEqual(row['total_ms'], 210 / 72000)

    def test_cold_model_change_always_resets(self):
        paths = [self.series[name][-1] for name in self.series]
        device = Device(paths)
        self.transact(device, paths, session=False)
        self.assertEqual((device.resets, device.uploads, device.launches), (2, 2, 2))

    def test_external_reset_or_failed_program_invalidates_session(self):
        paths = self.series['sonar'][:3]
        for fault in ('lost-state', 'warm-program'):
            with self.subTest(fault=fault):
                device = Device(paths, fault)
                with self.assertRaises(ValueError):
                    self.transact(device, paths)
                self.assertEqual(device.launches, 1)
                with self.assertRaises(ValueError):
                    self.transact(device, paths[1:])
                self.assertEqual(device.launches, 1)

    def test_error_stops_without_retry_and_new_call_primes(self):
        paths = self.series['sonar'][:3]
        for fault in ('reset', 'timeout', 'protocol', 'counters', 'output.bin', 'probabilities.bin'):
            with self.subTest(fault=fault):
                device = Device(paths, fault)
                with self.assertRaises(TimeoutError if fault == 'timeout' else ValueError):
                    self.transact(device, paths)
                self.assertEqual(device.launches, int(fault != 'reset'))
                device.fault = None
                device.status['protocol_errors'] = 0
                device.fixtures = device.fixtures[:device.launches] + device.fixtures
                self.transact(device, paths)
                self.assertEqual(device.resets, 2)

    def test_scores_only_requires_fresh_logits(self):
        paths = self.series['optdigits'][:3]
        with self.assertRaisesRegex(ValueError, 'stale output.bin'):
            self.transact(Device(paths, 'output.bin'), paths)


if __name__ == '__main__':
    unittest.main()
