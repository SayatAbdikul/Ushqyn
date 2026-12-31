"""Fast-build command limits and an optional small UART-to-array regression."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.phase7 import board
from tools.phase7.program_limits import validate_program
from tools.phase7.simulate_bridge import simulate
from tools.phase7.softmax import COMMAND, append_softmax, softmax, table_bytes


def classifier(folder):
    """Run a 4-channel identity classifier and reduce the first two scores."""
    w = bytes(int(i==j) for i in range(4) for j in range(4))
    coefficients = struct.pack("<ii",0,1)*4
    cfg = bytes([0,1,0,0,1,1,1,1,1,1,4,0,0,0,0,0])+struct.pack("<HBBI",8,0,2,0)
    table = table_bytes(.125)
    data = bytes([10,249,8,7])+bytes(12)
    payload = bytes(16)+w+coefficients+bytes(8)+cfg+bytes(32)+table
    rows = [(257,0,0,16),(257,16,0x8000,16),(257,32,0xa000,32),
            (257,64,0xa800,8),(257,72,0xc000,24),(2,0,0x80000000,0),
            (1,96,128,2),(0,0,0,0)]
    code = append_softmax(b"".join(COMMAND.pack(*r) for r in rows),128,1152,2)
    files = {"commands.bin":code,"input.bin":data,"payload.bin":payload,
             "output.bin":data[:2],"probabilities.bin":softmax(data[:2],table),
             "checks.txt":b"96 output.bin\n1152 probabilities.bin\n"}
    meta = dict(name="identity",engine="fast",model="vww",classes=2,
                input_bytes=len(data),command_bytes=len(code),command_count=len(code)//16,
                table_ext=128,output_ext=96,probability_ext=1152,score_scale=.125,
                dma_bytes=sum(n for op,_,_,n in COMMAND.iter_unpack(code) if op&255==1),
                payload_bytes=len(payload),hashes={k:board.sha(v) for k,v in files.items()})
    fixture = folder/meta["name"]
    fixture.mkdir()
    for name,content in files.items():
        (fixture/name).write_bytes(content)
    (fixture/"manifest.json").write_text(json.dumps(meta))
    (folder/"manifest.json").write_text(json.dumps([meta]))
    return fixture


class FastProgram(unittest.TestCase):
    def test_memory_layout(self):
        def verify(row):
            validate_program(COMMAND.pack(*row),{"engine":"fast"},fast=True)
        verify((257,0,65528,8))
        verify((2,0,0x80000000,0))
        for row in [(257,0,65528,9),(257,0,65536,8),(2,64,0x80000000,0)]:
            with self.assertRaises(ValueError):
                verify(row)
        with self.assertRaises(ValueError):
            validate_program(bytes(16384+16),{"engine":"fast"},fast=True)
        with tempfile.TemporaryDirectory() as temp:
            classifier(Path(temp))
            with self.assertRaisesRegex(ValueError,"engine"):
                board.load_fixtures(Path(temp))
            self.assertEqual(len(board.load_fixtures(Path(temp),fast=True)),1)

    @unittest.skipUnless("--rtl" in sys.argv,"add --rtl to run Verilator")
    def test_physical_interface(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            # Separate top for out-of-range probes with addressable test memory.
            sources = ["rtl/v2/target_pkg.sv","rtl/v2/scratchpad.sv","rtl/phase7/fast_dma.sv",
                       "rtl/phase7/fast_core.sv","rtl/phase7/fast_sequencer.sv",
                       "rtl/phase7/fast_uart_command.sv","rtl/phase7/softmax.sv",
                       "rtl/phase7/uart_burst_bridge.sv","test/phase7/fast_glue.sv"]
            subprocess.run(["verilator","--binary","--timing","-j","2","--Mdir",str(root/"glue"),
                            "--top-module","test_fast_glue",*sources],check=True,cwd=ROOT)
            subprocess.run([str(root/"glue/Vtest_fast_glue")],check=True)
            # Real engine, complete program and byte-level output checks.
            report = simulate([classifier(root)],root/"sim",fast=True)
            self.assertEqual(len(report["results"]),2)


if __name__=="__main__":
    unittest.main(argv=[arg for arg in sys.argv if arg!="--rtl"])
