// Use the external SRAM interface for all vectors. Exercise alternate
// weight pages, abort recovery, nonzero padding, and concurrent DMA.
module sparse_tb;
    bit clk, rst_n, start, abort_run, mem_req, mem_wr;
    logic busy, done;
    bit [15:0] mem_addr;
    bit [63:0] mem_wdata;
    logic [63:0] mem_rdata;
    logic [7:0] error_code;
    localparam integer WORDS=1024+512+64+16+1024+1;
    logic [63:0] data [0:4*WORDS-1];
    always #1 clk=!clk;
    initial #250000 $fatal(1, "Timeout");
    phase7_fast_engine dut (
        .clk, .rst_n, .start, .abort_run, .done, .busy, .error_code, .elapsed(),
        .mem_req, .mem_wr, .mem_addr, .mem_wdata, .mem_wstrb(8'hff), .mem_rdata
    );

    task automatic store(input int addr, input logic [63:0] v);
        mem_req=1; mem_wr=1; mem_addr=addr[15:0]; mem_wdata=v;
        @(negedge clk);
        mem_req=0; mem_wr=0;
    endtask
    task automatic operation(input int test_no, input bit cancel);
        integer off, beats;
        off = test_no*WORDS;
        for (int i=0; i<1024; i++) store(8*i,data[off+i]);
        for (int i=0; i<512; i++) store('h8000+8*i,data[off+1024+i]);
        for (int i=0; i<64; i++) store('ha000+8*i,data[off+1536+i]);
        for (int i=0; i<16; i++) store('ha800+8*i,data[off+1600+i]);
        store('hc000,64'h0519101000000100);
        store('hc008,64'h0000008000400519);
        store('hc010,test_no>=2 ? 64'h0000003fc0000600 : 64'h0000003f80000600);
        start=1; @(negedge clk); start=0;
        if (cancel) begin
            repeat(49) @(negedge clk);
            abort_run=1; @(negedge clk); abort_run=0;
            assert (!busy && !done);
        end else begin
            beats=0;
            while (!done) begin
                if (dut.tile.packed_valid && dut.tile.array_ready) beats++;
                mem_req=1; mem_wr=1; mem_addr=16'h8000; mem_wdata=~64'd0;
                @(negedge clk);
            end
            assert (!busy && error_code==0 && beats==int'(data[off+2640]));
            mem_wr=0;
            for (int i=0; i<1024; i++) begin
                mem_addr=16'('h6000+8*i);
                @(negedge clk);
                assert (mem_rdata==data[off+1616+i]) else
                    $fatal(1,"test %0d word %0d got %x expected %x",test_no,i,mem_rdata,data[off+1616+i]);
            end
            mem_req=0;
        end
    endtask
    initial begin
        $readmemh("vectors.hex",data);
        repeat(3) @(negedge clk);
        rst_n=1;
        operation(3,1);
        for (int i=0; i<4; i++) operation(i,0);
        $finish;
    end
endmodule
