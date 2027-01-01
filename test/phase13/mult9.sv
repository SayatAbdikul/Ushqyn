// Simulation model for the fixed signed registered Gowin multiplier.
// Fail on any other configuration. FPGA synthesis uses the device primitive.
module MULT9X9 #(parameter bit OUT_REG=0) (
    input logic [8:0] A, B, SIA, SIB,
    input logic ASIGN, BSIGN, ASEL, BSEL, CLK, CE, RESET,
    output logic [8:0] SOA, SOB,
    output logic [17:0] DOUT
);
    assign SOA=A;
    assign SOB=B;
    always_ff @(posedge CLK) begin
        assert (OUT_REG && ASIGN && BSIGN && !ASEL && !BSEL && !RESET && SIA==0 && SIB==0)
            else $fatal(1,"Unexpected multiplier configuration");
        if (CE) DOUT <= $signed(A)*$signed(B);
    end
endmodule
