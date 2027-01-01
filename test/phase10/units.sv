// Directed checks independent of the frozen neural network programs.
// Use the same top-level clock parameter as the memory contract model.
module phase7_memory;
    localparam integer CLOCK_HZ = 67500000;
    bit clk, rst_n;
    always #1 clk = !clk;
    initial #500000 $fatal(1, "test timed out");

    bit start, abort_run, mem_req, mem_wr;
    logic done, busy;
    logic [7:0] error_code;
    bit [15:0] mem_addr;
    bit [63:0] mem_wdata;
    logic [63:0] mem_rdata;
    phase7_fast_engine engine (
        .clk, .rst_n, .start, .abort_run, .done, .busy, .error_code, .elapsed(),
        .mem_req, .mem_wr, .mem_addr, .mem_wdata, .mem_wstrb(8'hff), .mem_rdata
    );

    task automatic store(input int addr, input logic [63:0] value);
        mem_req=1; mem_wr=1; mem_addr=addr[15:0]; mem_wdata=value;
        @(negedge clk);
        mem_req=0; mem_wr=0;
    endtask

    // Four pixels and three groups of four channels. Alternate the weight
    // pages and poison unused activation bytes to expose tail mistakes.
    function automatic int x(input int p, t, k);
        if (t>=k) return 99;
        if (k==4) return -128;
        return (p*5+t*3+k)%7-3;
    endfunction
    function automatic int w(input int c, t, k);
        if (t>=k) return 0;
        if (k==4) return -128;
        return (c*3+t*2+k)%5-2;
    endfunction
    task automatic dense(input int k);
        int pitch, sum, observed, beats;
        logic [63:0] data;
        pitch=(k+3)/4;
        store('hc000, {8'd4,8'd1,8'd3,pitch[7:0],32'd0});
        store('hc008, {32'd0,k[15:0],8'd4,8'd1});
        store('hc010, 64'd1024);
        for (int i=0; i<pitch*16; i+=8) begin
            for (int j=0; j<8; j++)
                data[8*j+:8]=8'(x(((i+j)/4)%4, i/16*4+j%4, k));
            store(i,data);
        end
        for (int g=0; g<3; g++) begin
            for (int t=0; t<k; t+=2) begin
                for (int j=0; j<8; j++)
                    data[8*j+:8]=8'(w(g*4+j%4,t+j/4,k));
                store('h8000+8*(g*((k+1)/2)+t/2),data);
            end
            for (int j=0; j<4; j++) store('ha000+32*g+j*8,64'h100000000);
            store('ha800+8*g, k==4 ? 64'h0a0a0a0a : 0);
        end
        start=1;
        @(negedge clk);
        start=0;
        beats=0;
        while (!done) begin
            if (engine.val && engine.tile_ready) beats++;
            @(negedge clk);
        end
        assert (!busy && error_code==0);
        assert (beats == 3*((k%4==0 || k%4==3) ? (k+3)/4 : (k+1)/2));
        for (int i=0; i<48; i+=8) begin
            mem_req=1; mem_addr=16'('h4000+i);
            @(negedge clk);
            mem_req=0;
            for (int j=0; j<8; j++) begin
                sum=0;
                for (int t=0; t<k; t++)
                    sum+=x((i+j)/4%4,t,k)*w(i/16*4+j%4,t,k);
                if (k==4) sum=sum/1024;
                observed=int'($signed(mem_rdata[j*8+:8]));
                assert (observed==sum)
                    else $fatal(1,"K=%0d byte=%0d got %0d expected %0d",k,i+j,observed,sum);
            end
        end
    endtask

    bit req, wr;
    bit [23:0] addr;
    bit [63:0] data;
    bit [7:0] mask;
    logic ready, rvalid, port_busy, missed;
    logic [63:0] response;
    wire [31:0] dq;
    v2_hs_sdram_burst_port #(.CLOCK_HZ(CLOCK_HZ)) port (
        .clk, .clk_sdram(clk), .rst_n, .ext_req(req), .ext_wr(wr), .ext_addr(addr),
        .ext_wdata(data), .ext_wstrb(mask), .ext_ready(ready), .ext_rvalid(rvalid),
        .ext_rdata(response), .port_busy, .init_done(), .refresh_deadline_missed(missed),
        .debug_status(), .O_sdram_clk(), .O_sdram_cke(), .O_sdram_cs_n(),
        .O_sdram_cas_n(), .O_sdram_ras_n(), .O_sdram_wen_n(), .O_sdram_dqm(),
        .O_sdram_addr(), .O_sdram_ba(), .IO_sdram_dq(dq)
    );
    int bursts;
    always @(posedge clk) if (port.cmd_en && port.cmd==5) bursts++;

    task automatic transfer(input int a, input bit write_op, input logic [7:0] strobe,
                            input logic [63:0] value);
        while (!ready) @(negedge clk);
        addr=a[23:0]; wr=write_op; mask=strobe; data=value; req=1;
        @(negedge clk);
        req=0;
        if (!write_op) begin
            while (!rvalid) @(negedge clk);
            assert (response==value)
                else $fatal(1,"address %h got %h expected %h",addr,response,value);
        end
    endtask

    initial begin
        repeat (4) @(negedge clk);
        rst_n=1;
        for (int i=1; i<=20; i++) dense(i);
        dense(27); dense(63); dense(64); dense(65); dense(66); dense(255); dense(256);
        for (int i=0; i<2048; i+=8) transfer(i,1,'hff,{~i,i});
        while (port_busy) @(negedge clk);
        // Full row at two clocks per request, even across line boundaries.
        for (int i=0; i<1024; i+=8) transfer(i,0,'hcf,{~i,i});
        assert (bursts==1);
        // Start in the middle of a row and stall long enough to evict a
        // pair. The port must refetch it, including after a masked write.
        transfer(1080,0,'hcf,{~32'd1080,32'd1080});
        repeat (40) @(negedge clk);
        transfer(1088,0,'hc2,{~32'd1088,32'd1088});
        assert (bursts==3);
        transfer(1088,1,'h81,64'h55000000000000cc);
        transfer(1088,0,'h01,64'h55fffbbf000004cc);
        transfer(64,0,'h01,{~32'd64,32'd64});
        transfer('h7ffff8,1,'hff,64'h1122334455667788);
        transfer('h7ffff8,0,'hcf,64'h1122334455667788);
        while (port_busy) @(negedge clk);
        assert (!missed && port.controller.refresh_count>0);
        $display("PASS dense tails, extreme products, row streaming, eviction, masked writes and refresh");
        $finish;
    end
endmodule
