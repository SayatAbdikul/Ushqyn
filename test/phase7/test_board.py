"""Exercise the Phase 7 runner over an in-memory UART. No device access."""
import binascii
import io
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.phase7 import board, fixtures


class MockSerial:
    """Check actual request frames and emulate firmware responses for host tests."""

    def __init__(self, programs, fault=None, fast=False):
        self.by_program = {x.files["commands.bin"]:x for x in programs}
        self.fault = fault
        self.fast = fast
        self.commands = bytearray(32768)
        self.ram = bytearray(8*1024*1024)
        self.rx = b""
        self.score = 0
        self.regs = b"\0"*4+b"SEQ4"+bytes(24)
        self.launched = 0

    def dispatch(self, op, addr, payload, length):
        if op==1:
            return bytes([2,2,8,64,0,128,0,24,4,32,1,0,0,128])
        if op==8:
            return b"BW\0\1"
        if op==5:
            return bytes(38)
        if op==7:
            self.score=0
            self.commands[:]=bytes(len(self.commands))
            return b""
        if op==9:
            assert 1<=length<=256 and addr>=0x800000
            start = addr-0x800000
            self.ram[start:start+length]=payload
            return b""
        if op==2:
            if addr>=0x800000:
                start = addr-0x800000
                data = self.ram[start:start+length]
                if self.fault=="load" and not self.launched:
                    data[0]^=1
                return bytes(data)
            if addr>=board.PROGRAM:
                start = addr-board.PROGRAM
                return bytes(self.commands[start:start+length])
            if addr==board.MARK:
                return b"SMX1"+struct.pack("<I",self.score)
            if board.SEQ<=addr<board.MARK:
                return self.regs[addr-board.SEQ:addr-board.SEQ+length]
        if op==3:
            if addr>=board.PROGRAM:
                start=addr-board.PROGRAM
                self.commands[start:start+length]=payload
                return b""
            if addr==board.SEQ+28:
                assert payload==bytes(2)
                return b""
            if addr==board.SEQ:
                assert payload==b"\1"
                self.launched+=1
                fixture = next(f for k,f in self.by_program.items() if self.commands.startswith(k))
                row = fixture.row
                n = row["classes"]
                assert self.ram[:row["input_bytes"]]==fixture.files["input.bin"]
                a,b=row["output_ext"],row["probability_ext"]
                self.ram[a:a+n]=fixture.files["output.bin"]
                if self.fault!="stale":
                    self.ram[b:b+n]=fixture.files["probabilities.bin"]
                self.score=2030 if self.fault=="timer" else 1512
                counters=[2000,1500,450,0 if self.fast else 120,row["command_count"]-1,0]
                self.regs=bytes(4)+b"SEQ4"+struct.pack("<6I",*counters)
                return b""
        raise AssertionError(f"unexpected operation {op} {addr:x}")

    def write(self, packet):
        assert not self.rx
        assert packet[:3]==b"\xa5\x5a\x02"
        assert binascii.crc_hqx(packet[2:-2],65535)==int.from_bytes(packet[-2:],"little")
        op=packet[3]
        addr=int.from_bytes(packet[5:8],"little")
        invalid = self.fast and op==2 and addr==board.PROGRAM+16384
        result=b"" if invalid else self.dispatch(op,addr,packet[10:-2],int.from_bytes(packet[8:10],"little"))
        body=bytes([2,op|128])+packet[4:8]+struct.pack("<H",1+len(result))+bytes([4 if invalid else 0])+result
        self.rx=b"\xa5\x5a"+body+struct.pack("<H",binascii.crc_hqx(body,65535))
        return len(packet)

    def read(self,n):
        reply,self.rx=self.rx[:n],self.rx[n:]
        return reply


class TestBoard(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        rows=[fixtures.local(self.root,m) for m in ("kws","vww")]
        (self.root / "manifest.json").write_text(json.dumps(rows))
        self.fixtures=board.load_fixtures(self.root)

    def test_frames_and_both_counters(self):
        stream=io.StringIO()
        transport=MockSerial(self.fixtures)
        result=board.screen(board.BurstTiledClient(transport),self.fixtures,27000000,stream,
                            physical_board=False)
        rows=list(map(json.loads,stream.getvalue().splitlines()))
        self.assertEqual(transport.launched,8)
        self.assertEqual(len(rows),8)
        self.assertTrue(all(r["score_cycles"]==1512 and r["elapsed_cycles"]==2000 and
                            not r["physical_board"] for r in rows))
        self.assertEqual(result["local-kws-pinned"]["timed_executions"],3)
        self.assertEqual(result["local-vww-pinned"]["target_cycles"],425579)

    def test_corrupt_fixture(self):
        (self.root/"local-vww-pinned"/"output.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            board.load_fixtures(self.root)

    def test_only_matched_inputs_count(self):
        rows = {f"original-kws-{i or 'pinned'}":dict(mean_cycles=100000+i,
                mean_score_cycles=99000+i,max_cycles=100010+i,timed_executions=3)
                for i in range(5)}
        rows["original-kws-stress"] = {}
        rows["local-vww-pinned"] = {}
        summary = board.original_means(rows,27000000)
        self.assertEqual(list(summary),["kws"])
        self.assertEqual(summary["kws"]["timed_runs"],15)
        self.assertAlmostEqual(summary["kws"]["mean_total_ms"],100002/27000)
        self.assertTrue(summary["kws"]["within_published_target"])

    def test_fast_build_check_before_launch(self):
        for fixture in self.fixtures:
            fixture.row["engine"]="fast"
        wrong=MockSerial(self.fixtures)
        with self.assertRaisesRegex(ValueError,"16 KiB"):
            board.screen(board.BurstTiledClient(wrong),self.fixtures,27000000,io.StringIO(),
                         physical_board=False)
        self.assertEqual(wrong.launched,0)
        right=MockSerial(self.fixtures,fast=True)
        board.screen(board.BurstTiledClient(right),self.fixtures,27000000,io.StringIO(),
                     physical_board=False,check_ram=True)
        self.assertEqual(right.launched,8)

    def test_bad_readback_timer_and_stale_output(self):
        for fault, launches, msg in [("load",0,"payload readback"),("timer",1,"timing counters"),
                                     ("stale",1,"output mismatch")]:
            with self.subTest(fault=fault):
                transport=MockSerial(self.fixtures,fault)
                with self.assertRaisesRegex(ValueError,msg):
                    board.screen(board.BurstTiledClient(transport),self.fixtures,27000000,io.StringIO(),
                                 physical_board=False)
                self.assertEqual(transport.launched,launches)


if __name__=="__main__":
    unittest.main()
