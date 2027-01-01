"""Exercise the command RAM with continuous requests and one-cycle reads."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[2]

BENCH = """
module scratchpad_tb;
    logic clk, rst_n, req, wr, ready, rvalid;
    logic [23:0] addr;
    logic [63:0] wdata, rdata;
    logic [7:0] wstrb;
    logic [63:0] expected [0:511];
    v2_scratchpad #(.MEM_BYTES(4096)) dut (.*);

    task automatic tick;
        #1 clk=1;
        #1 clk=0;
        #1;
    endtask

    // Present the next request immediately. A pending write must keep
    // its original address, strobe and data while the new request waits.
    task automatic access_word(input integer i, input bit store,
                               input logic [7:0] mask, input logic [63:0] data);
        req=1; wr=store; addr=24'(8*i); wstrb=mask; wdata=data;
        #1;
        if (!ready) tick();
        if (ready !== 1) $fatal(1,"request stalled at word %d",i);
        tick();
        if (store) begin
            if (ready !== 0 || rvalid !== 0) $fatal(1,"missing write stall");
            for (int b=0;b<8;b++)
                if (mask[b]) expected[i][8*b+:8]=data[8*b+:8];
        end else begin
            if (ready !== 1 || rvalid !== 1 || rdata !== expected[i])
                $fatal(1,"fetch %d expected %h got %h",i,expected[i],rdata);
        end
    endtask

    task automatic reject(input logic [23:0] bad);
        req=1; wr=1; addr=bad; wstrb=8'hff; wdata=0;
        #1;
        if (ready !== 0) $fatal(1,"accepted bad address %h",bad);
        tick();
        if (rvalid !== 0) $fatal(1,"unexpected read");
    endtask

    initial begin
        clk=0; rst_n=0; req=0; addr=0; wr=0; wdata=0; wstrb=0;
        tick();
        rst_n=1;
        for (int i=0;i<512;i++) access_word(i,1,8'hff,{i,~i});
        for (int i=0;i<512;i++) access_word(i,0,0,0);
        // Match the UART's replicated byte and one-hot byte strobe.
        for (int b=0;b<8;b++) access_word(511,1,8'h01<<b,{8{8'(b+1)}});
        access_word(511,0,0,0);
        for (int i=0;i<256;i++) access_word(i,1,8'(i),64'h0987654321abcdef);
        access_word(255,0,0,0);
        reject(24'h001000);
        reject(24'h003ff8);
        reject(24'h000001);
        req=0; rst_n=0; tick();
        rst_n=1;
        for (int i=0;i<512;i++) access_word(i,0,0,0);
        req=0; tick();
        if (rvalid !== 0) $fatal(1,"stale response");
        $finish;
    end
endmodule
"""


class ScratchpadTest(unittest.TestCase):
    def test_command_ram(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            bench = path/'scratchpad_tb.sv'
            bench.write_text(BENCH)
            subprocess.run(['verilator', '--binary', '--assert', '-j', '2',
                            '--top-module', 'scratchpad_tb', ROOT/'rtl/phase14/scratchpad.sv',
                            bench], cwd=path, check=True, stdout=subprocess.DEVNULL)
            subprocess.run([path/'obj_dir/Vscratchpad_tb'], cwd=path, check=True)


if __name__ == '__main__':
    unittest.main()
