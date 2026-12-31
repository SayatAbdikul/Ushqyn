"""Exercise the shipped evidence without models, hardware or vendor tools."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7 import release
from tools.phase7.board import main as preflight
from tools.phase7.compare import read, compare


class ReleaseTest(unittest.TestCase):
    def test_package_and_host_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            manifest = release.materialize(folder)
            image = folder/release.IMAGE
            args = ['board.py','--fast','--release',str(release.FILES),
                    '--bitstream',str(image),'--fixtures',str(folder/'programs'),
                    '--output',str(folder/'offline'),'--timer-hz']
            with patch.object(sys,'argv',args+['27000000']), self.assertRaises(SystemExit):
                preflight()
            self.assertFalse((folder/'offline').exists())
            with patch.object(sys,'argv',args+[str(manifest['timer_hz'])]):
                preflight()
            summary = read(folder/'offline/summary.json')
            self.assertEqual(summary['status'],'verified-offline')
            self.assertFalse(summary['physical_board'])
            # Extraction must never silently replace a locally edited file.
            image.write_bytes(b'changed image')
            with self.assertRaisesRegex(ValueError, 'existing file differs'):
                release.materialize(folder)
            self.assertEqual(image.read_bytes(),b'changed image')

    def test_latency_gate_is_per_model(self):
        evidence = release.EVIDENCE
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            release.materialize(folder)
            inventory = read(folder/'programs/manifest.json')
        fixed = read(evidence/'bridge.json')
        dram = read(evidence/'memory.json')
        oracle = read(evidence/'reference.json')
        for row in fixed['results']:
            if row['fixture'].startswith('original-vww-') and row['stall_seed']==6063:
                row['elapsed_cycles'] += 400000
        result = compare(inventory,fixed,dram,oracle,dram['clock_hz'])
        self.assertTrue(result['models']['kws']['simulated_pass'])
        self.assertFalse(result['models']['vww']['simulated_pass'])
        self.assertFalse(result['simulated_pass'])
        fixed['results'].pop()
        with self.assertRaisesRegex(ValueError,'missing run'):
            compare(inventory,fixed,dram,oracle,dram['clock_hz'])


if __name__=='__main__':
    unittest.main()
