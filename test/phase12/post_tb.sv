// Compare the reduced shifter to the original 65-bit datapath. The scale
// range covers zero, every signed input extreme, and all 64 shift counts.
module phase12_post_check;
    bit clk, rst_n, flush, valid, ready;
    always #1 clk = !clk;
    logic signed [31:0] sum, bias, multiplier;
    logic signed [7:0] zp, old_y, new_y;
    logic [5:0] shift;
    logic old_ready, old_valid, new_ready, new_valid;
    phase7_reference old_post(clk,rst_n,flush,valid,old_ready,sum,bias,multiplier,
        shift,zp,old_valid,ready,old_y);
    phase7_post new_post(clk,rst_n,flush,valid,new_ready,sum,bias,multiplier,
        shift,zp,new_valid,ready,new_y);
    integer checks;
    always @(posedge clk) begin
        if (old_ready!==new_ready || old_valid!==new_valid) $fatal(1,"handshake");
        if (old_valid && old_y!==new_y) $fatal(1,"output");
        if (old_valid && ready) checks<=checks+1;
    end
    initial begin
        repeat(3) @(negedge clk);
        rst_n=1;
        for (integer i=0; i<65536; i++) begin
            ready=($urandom_range(0,15)!=0);
            valid=($urandom_range(0,15)!=0);
            flush=i%619==0;
            sum=$signed($urandom);
            bias=$signed($urandom);
            multiplier=$signed($urandom & 'h7fffffff);
            zp=8'($urandom);
            shift=i[5:0];
            case (i[9:6])
                0: begin sum=32'sh80000000; bias=sum; multiplier='h7fffffff; end
                1: begin sum='h7fffffff; bias=sum; multiplier='h7fffffff; end
                2: begin sum=32'sd1; bias=0; multiplier=1; end
                3: begin sum=32'sd255; bias=0; multiplier=1; end
                4: begin sum=-32'sd255; bias=0; multiplier=1; end
                5: begin sum=-32'sd256; bias=0; multiplier=1; end
                6: begin sum=32'sd256; bias=0; multiplier=1; end
                7: multiplier=0;
                8: begin sum=32'sd1 << i[4:0]; bias=0; multiplier=1; end
                9: begin sum=32'sd257 << i[4:0]; bias=0; multiplier=1; end
                default: ;
            endcase
            @(negedge clk);
        end
        valid=0; ready=1;
        repeat (10) @(negedge clk);
        if (checks<50000) $fatal(1,"insufficient coverage");
        $display("PASS %0d arithmetic comparisons",checks);
        $finish;
    end
endmodule
