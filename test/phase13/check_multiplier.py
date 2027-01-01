"""Optional exhaustive comparison with the local GW2A simulation library."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hardware.phase7.route import GOWIN


def check_device():
    library = (GOWIN/'simlib/gw2a/prim_sim.v').read_text(errors='replace')
    begin = library.index('module MULT9X9 ')
    vendor = library[begin:library.index('endmodule', begin)+9]
    model = Path(__file__).with_name('mult9.sv').read_text()
    with TemporaryDirectory() as tmp:
        tb = Path(tmp)/'compare.sv'
        tb.write_text(vendor+'\n'+model.replace('module MULT9X9 ', 'module observed ')+"""
module global_reset;
    wire GSRO=1;
endmodule
module compare;
    global_reset GSR();
    bit clk, ce;
    logic signed [8:0] x,y;
    wire signed [17:0] native_out, observed_out;
    MULT9X9 #(.OUT_REG(1'b1)) native (
        .CLK(clk),.RESET(1'b0),.CE(ce),.ASIGN(1'b1),.BSIGN(1'b1),.A(x),.B(y),
        .SIA(9'd0),.SIB(9'd0),.ASEL(1'b0),.BSEL(1'b0),.DOUT(native_out));
    observed #(.OUT_REG(1'b1)) model (
        .CLK(clk),.RESET(1'b0),.CE(ce),.ASIGN(1'b1),.BSIGN(1'b1),.A(x),.B(y),
        .SIA(9'd0),.SIB(9'd0),.ASEL(1'b0),.BSEL(1'b0),.DOUT(observed_out));
    initial begin
        for (int a=-256;a<256;a++) for (int b=-128;b<128;b++) begin
            x=a; y=b; ce=1; #2 clk=1; #2 clk=0;
            if (native_out!==observed_out || native_out!==a*b) $fatal(1,"product %d %d",a,b);
            x=~x; ce=0; #2 clk=1; #2 clk=0;
            if (native_out!==observed_out || native_out!==a*b) $fatal(1,"stall");
        end
        $display("Passed 131072 signed products and 131072 clock holds");
    end
endmodule
""")
        subprocess.run(['iverilog','-g2012','-s','compare','-o','check',tb], cwd=tmp, check=True)
        subprocess.run(['vvp','check'], cwd=tmp, check=True)


if __name__ == '__main__':
    check_device()
