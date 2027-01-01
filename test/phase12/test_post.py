"""Compare the narrow output shifter to the original for all shift counts."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]


class RequantizerTest(unittest.TestCase):
    def test_stalls_and_saturation(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            ref = (ROOT/'rtl/phase7/post.sv').read_text()
            (work/'reference.sv').write_text(ref.replace(
                'module phase7_post', 'module phase7_reference'))
            top = 'phase12_post_check'
            subprocess.run(['verilator', '-j', '2', '--binary', '--timing',
                            '--top-module', top, ROOT/'test/phase12/post_tb.sv',
                            'reference.sv', ROOT/'rtl/phase12/post.sv'],
                           cwd=work, check=True, stdout=subprocess.DEVNULL)
            result = subprocess.check_output([work/'obj_dir'/('V'+top)], cwd=work, text=True)
            self.assertIn('arithmetic comparisons', result)
