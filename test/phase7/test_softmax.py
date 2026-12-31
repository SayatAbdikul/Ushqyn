"""Software contract and optional end-to-end adversarial classifier tests."""
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.phase7.softmax import COMMAND, SDRAM, UNIT, append_softmax, softmax, table_bytes
from tools.phase7.simulate_bridge import simulate


def program(n, address=128):
    # Copy scores without invoking a classifier, preserving score DMA timing.
    return b"".join(COMMAND.pack(*row) for row in [
        (257,0,address,n),(0x203,0,0,0),(1,32,address,n),(0x203,0,0,0),(0,0,0,0)])


class TestContract(unittest.TestCase):
    def test_distribution(self):
        self.assertEqual(softmax(b"\x80\x7f",table_bytes(1)),b"\x80\x7f")
        self.assertEqual(softmax(b"\x7f\x80",table_bytes(1)),b"\x7f\x80")
        self.assertEqual(softmax(bytes(2),table_bytes(0.1)),bytes(2))
        self.assertEqual(softmax(bytes(12),table_bytes(0.1)),b"\x95"*12)
        self.assertEqual(table_bytes(0.125,2),table_bytes(.25))
        self.assertEqual(int.from_bytes(table_bytes(.5)[:4],"little"),UNIT)

    def test_errors(self):
        for scale in (0,-1,math.inf,math.nan):
            with self.assertRaises(ValueError):
                table_bytes(scale)
        for scores, lut in [(bytes(3),table_bytes(.5)),(bytes(2),bytes(1024)),(bytes(12),bytes(12))]:
            with self.assertRaises(ValueError):
                softmax(scores,lut)
        for args in [(program(2),256,1024,2),(program(12),256,32,12),
                     (program(12),256,2048,2),(program(12),257,2048,12),
                     (program(2,5),256,2048,2),(program(2),256,SDRAM,2),
                     (program(2)[:-16],256,2048,2),(program(2),256,2048,8),
                     (COMMAND.pack(0x203,0,0,0)*2040+program(2),256,2048,2)]:
            with self.assertRaises(ValueError):
                append_softmax(*args)

    def test_scratch_addresses(self):
        for addr in (0,128,1040,32752):
            cmd = append_softmax(program(12,addr),256,2048,12)
            rows = list(COMMAND.iter_unpack(cmd))
            self.assertEqual(rows[-6],(4,0,0,0))
            _,source,table,dest = rows[-4]
            self.assertEqual(source,addr)
            self.assertTrue(source+16<=table or dest+16<=source)
            self.assertEqual(rows[-3],(1,2048,dest,12))

    @unittest.skipUnless("--rtl" in sys.argv,"add --rtl to exercise Verilator")
    def test_bridge_edges(self):
        rng=random.Random(13071)
        cases = [(bytes(2),1.),(bytes(12),1.),(b"\x80\x7f",.1),(b"\x7f\x80",1.),
                 (b"\x80"*11+b"\x7f",1.), (b"\x7f"+b"\x80"*11,1.)]
        cases.extend((rng.randbytes(n),scale) for n in (2,12)
                     for scale in (.003,.015625,.14,.35,10.0) for _ in range(3))
        with tempfile.TemporaryDirectory() as tmp:
            dirs=[]
            for index,(scores,scale) in enumerate(cases):
                folder=Path(tmp)/str(index)
                folder.mkdir()
                n=len(scores)
                addr=(0,128,1040,32752)[index%4]
                table=table_bytes(scale)
                cmd=append_softmax(program(n,addr),256,2048,n)
                (folder/"commands.bin").write_bytes(cmd)
                (folder/"input.bin").write_bytes(scores)
                (folder/"payload.bin").write_bytes(bytes(256)+table)
                (folder/"output.bin").write_bytes(scores)
                (folder/"probabilities.bin").write_bytes(softmax(scores,table))
                (folder/"checks.txt").write_text("32 output.bin\n2048 probabilities.bin\n")
                dirs.append(folder)
            result=simulate(dirs,Path(tmp),hold=53)
            self.assertEqual(len(result["results"]),2*len(cases))


if __name__=="__main__":
    unittest.main(argv=[arg for arg in sys.argv if arg!="--rtl"])
