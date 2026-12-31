// Boardless interface regression. Use this engine only in this testbench.
// A stub RUN copies the last 64-bit storage word to the first scratch word.
module phase7_fast_engine (
    input logic clk, rst_n, start, abort_run,
    output logic busy, done, output logic [7:0] error_code,
    output logic [31:0] elapsed,
    input logic mem_req, mem_wr,
    input logic [15:0] mem_addr,
    input logic [7:0] mem_wstrb,
    input logic [63:0] mem_wdata,
    output logic [63:0] mem_rdata
);
    logic [63:0] words[0:8191];
    assign error_code = 0;
    always_ff @(posedge clk) begin
        if (!rst_n || abort_run) begin
            busy<=0; done<=0; elapsed<=0;
        end else begin
            done<=0;
            if (busy && mem_req) $fatal(1,"access to busy engine");
            if (start) begin busy<=1; elapsed<=0; end
            else if (busy) begin
                elapsed<=elapsed+1;
                if (elapsed==32) begin
                    words[0]<=words[8191];busy<=0;done<=1;
                end
            end else if (mem_req) begin
                if (mem_addr[2:0]!=0) $fatal(1,"unaligned memory");
                if (!mem_wr) mem_rdata<=words[mem_addr[15:3]];
                else for (int i=0;i<8;i++)
                    if (mem_wstrb[i]) words[mem_addr[15:3]][8*i+:8]<=mem_wdata[8*i+:8];
            end
        end
    end
endmodule

module test_fast_glue;
    logic clk=0, rst_n=0, rx_valid=0, tx_valid, tx_ready=0;
    logic [7:0] rx_data, tx_data;
    logic ext_req, ext_wr, ext_rvalid=0, engine_busy, dma_busy;
    logic [23:0] ext_addr;
    logic [63:0] ext_wdata, ext_rdata;
    logic [7:0] ext_wstrb;
    logic [63:0] mem[0:5];
    phase7_uart_burst_bridge dut(
        .clk(clk),.rst_n(rst_n),.rx_valid(rx_valid),.rx_data(rx_data),
        .tx_valid(tx_valid),.tx_data(tx_data),.tx_ready(tx_ready),
        .ext_req(ext_req),.ext_wr(ext_wr),.ext_addr(ext_addr),
        .ext_wdata(ext_wdata),.ext_wstrb(ext_wstrb),
        .ext_ready(1'b1),.ext_rvalid(ext_rvalid),.ext_rdata(ext_rdata),
        .memory_initialized(1'b1),.memory_port_busy(1'b0),
        .engine_busy(engine_busy),.dma_busy(dma_busy)
    );
    always #5 clk = !clk;
    always @(posedge clk) begin
        ext_rvalid<=ext_req && !ext_wr;
        if (ext_req && !ext_wr) ext_rdata<=mem[ext_addr[5:3]];
        if (ext_req && ext_wr)
            for (int i=0;i<8;i++)
                if (ext_wstrb[i]) mem[ext_addr[5:3]][i*8+:8]<=ext_wdata[i*8+:8];
        if (dma_busy && engine_busy) $fatal(1,"concurrent DMA and engine");
    end
    function automatic [15:0] crc_byte(input [15:0] prev, input [7:0] data);
        logic [15:0] v;
        v=prev ^ {data,8'd0};
        for (int i=0;i<8;i++) v=v[15] ? (v<<1)^16'h1021 : (v<<1);
        return v;
    endfunction
    task automatic send(input [7:0] value);
        rx_valid=1;rx_data=value;@(negedge clk);
    endtask
    task automatic write(input [23:0] addr,input integer length,input [511:0] data,input [7:0] expected);
        logic [15:0] crc;
        logic [63:0] header;
        logic [7:0] v;
        integer i;
        header={length[15:0],addr,8'd1,8'd3,8'd2};
        crc=16'hffff;
        tx_ready=0;
        send(8'ha5);send(8'h5a);
        for (i=0;i<8+length;i++) begin
            v=i<8 ? header[i*8+:8] : data[(i-8)*8+:8];
            send(v);crc=crc_byte(crc,v);
        end
        send(crc[7:0]);send(crc[15:8]);
        rx_valid=0;tx_ready=1;
        i=0;
        while (i<13) begin
            if (tx_valid) begin
                if (i==10 && tx_data!=expected) $fatal(1,"UART status %d expected %d",tx_data,expected);
                i=i+1;
            end
            @(negedge clk);
        end
        tx_ready=0;
    endtask
    task automatic launch(input [7:0] expected);
        write(24'h410000,1,1,0);
        while (dut.seq_busy) @(negedge clk);
        if (dut.seq_error!=expected) $fatal(1,"seq status %d expected %d",dut.seq_error,expected);
    endtask
    initial begin
        #1000000 $fatal(1,"timeout");
    end
    initial begin
        mem[0]=64'h11223344_55667788;
        mem[1]=64'haabbccdd_eeff0011;
        repeat(4) @(negedge clk);
        rst_n=1;
        // Last word of upper 32 KiB, including byte 65535. RUN then DMA
        // with no WAIT: the sequencer must serialize them automatically.
        write(24'h500000,64,{
            128'b0,
            32'd5,32'd0,32'd8,32'd1,
            32'd0,32'h80000000,32'd0,32'd2,
            32'd8,32'd65528,32'd0,32'd257},0);
        launch(0);
        if (mem[1]!=64'haabbcc44_55667788 || dut.seq_overlap!=0 ||
            dut.seq_engine_cycles!=33 || dut.seq_index!=3) $fatal(1,"DMA data or timing");
        write(24'h500000,16,{384'b0,32'd9,32'd65528,32'd0,32'd257},0);
        launch(1);
        write(24'h500000,16,{384'b0,32'd8,32'd65536,32'd0,32'd257},0);
        launch(1);
        write(24'h500000,16,{384'b0,32'd0,32'h80000000,32'd64,32'd2},0);
        launch(1);
        // Reject access beyond the 16 KiB list and any crossing frame.
        write(24'h504000,1,1,4);
        write(24'h503fff,2,1,4);
        write(24'h503ff0,16,0,0);
        write(24'h41001c,2,1023,0);
        launch(0);
        if (dut.seq_index!=1023) $fatal(1,"last entry");
        write(24'h503ff0,16,3,0);
        launch(7);
        write(24'h41001c,2,1024,0);
        launch(1);
        $display("PASS upper-bank DMA, masked tail, serialized RUN, range and entry guards");
        $finish;
    end
endmodule
