// Directed checks independent of the frozen neural network programs.
// Use the same top-level clock parameter as the memory contract model.
module phase7_memory #(parameter integer CLOCK_HZ = 67500000);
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
        store('hc010, {32'd4,32'd1024});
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

    // One 16-byte block per four pixels and four channels. Use a nonzero
    // base, poison incomplete blocks and give every channel its own bias.
    task automatic image(input int pixels, ng, seed);
        int p, c;
        logic [63:0] words;
        for (int i=0; i<((pixels+3)/4)*ng*16; i+=8) begin
            for (int j=0; j<8; j++) begin
                p=i/(16*ng)*4+(i+j)/4%4;
                c=i/16%ng*4+j%4;
                words[j*8+:8]=p<pixels ? 8'(x(p,c,seed)) : 8'd99;
            end
            store('h200+i,words);
        end
        for (int g=0; g<ng; g++) begin
            for (int j=0; j<4; j++) store('ha000+32*g+j*8,{32'd1,32'(g*4+j+1)});
            store('ha800+8*g,0);
        end
    endtask

    // Width 5, stride 1, 3x3 filters. Check the row and column limits
    // independently of how the engine gathers its four shared halo words.
    task automatic narrow(input int h, ng, input bit interrupt);
        int p, c, col, row, t, sum, got, beats, gaps, blocks;
        logic [63:0] words;
        blocks=(5*h+3)/4;
        store('hc000,{8'd5,h[7:0],ng[7:0],ng[7:0],8'd1,8'd1,8'd1,8'd1});
        store('hc008,{8'h80,16'd32,-8'sd5,16'd9,8'd5,h[7:0]});
        // Initial bank 2, origin -2*ng rows, jump ng rows.
        store('hc010,{6'd0,6'(ng),2'd2,7'(2*ng),11'(5*h),8'd0,8'd7,16'd1024});
        image(5*h,ng,interrupt ? 23 : 19);
        // Every row stores three taps followed by an unused fourth word.
        for (int g=0; g<ng; g++)
            for (int i=0; i<48; i+=8) begin
                for (int j=0; j<8; j++) begin
                    t=i/16*3+(i+j)/4%4;
                    words[j*8+:8]=(i+j)/4%4==3 ? 8'd71 : 8'(w(4*g+j%4,t,9));
                end
                store('h8000+48*g+i,words);
            end
        start=1;
        @(negedge clk);
        start=0;
        beats=0;
        gaps=0;
        while (!done) begin
            if (interrupt && beats==10) begin
                // A partial reduction and earlier results are in flight.
                assert (busy && engine.tile_busy && !engine.lst);
                abort_run=1;
                @(negedge clk);
                abort_run=0;
                repeat (8) begin
                    assert (!busy && !done && !engine.emit_word && !engine.tile_busy);
                    @(negedge clk);
                end
                return;
            end
            if (engine.val && engine.tile_ready) begin
                assert (engine.fst==(beats%4==0) && engine.lst==(beats%4==3));
                beats++;
            end else if (!engine.val && beats>0 && beats<4*blocks*ng) gaps++;
            @(negedge clk);
        end
        assert (!interrupt && !busy && error_code==0 && beats==4*blocks*ng);
        // One group of four beats needs one extra cycle to promote the
        // next four origins. Two or more groups hide the promotion.
        assert (gaps==(ng==1 ? blocks-1 : 0))
            else $fatal(1, "Unexpected issue gaps %0d for ng=%0d blocks=%0d", gaps,ng,blocks);
        for (int i=0; i<blocks*ng*16; i+=8) begin
            mem_req=1; mem_addr=16'('h4000+i);
            @(negedge clk);
            mem_req=0;
            for (int j=0; j<8; j++) begin
                p=i/(16*ng)*4+(i+j)/4%4;
                c=i/16%ng*4+j%4;
                sum=c+1+7;
                for (t=0; t<9; t++) begin
                    row=p/5+t/3-1;
                    col=p%5+t%3-1;
                    sum+=w(c,t,9)*((p>=5*h || row<0 || row>=h || col<0 || col>=5) ?
                                     -5 : x(row*5+col,c,19));
                end
                got=int'($signed(mem_rdata[j*8+:8]));
                assert (got==sum)
                    else $fatal(1,"narrow pixel=%0d channel=%0d got %0d expected %0d",p,c,got,sum);
            end
        end
    endtask

    // Check all four possible tail lengths with broadcast unit weights.
    // Invalid inputs must contribute zero, even with a nonzero input pad.
    task automatic pooling(input int k);
        int c, sum, got, beats;
        store('hc000,{k[7:0],8'd1,8'd2,8'd2,8'd0,8'd0,8'd1,8'd2});
        store('hc008,{8'd1,16'd32,8'd13,k[15:0],8'd1,8'd1});
        store('hc010,{32'd1,8'd0,-8'sd7,16'd1024});
        image(k,2,19);
        store('h8000,64'h71717171_01010101);
        start=1;
        @(negedge clk);
        start=0;
        beats=0;
        while (!done) begin
            if (engine.val && engine.tile_ready) beats++;
            if (engine.pending && engine.idx!=0) assert (engine.raw=={4{-8'sd7}});
            @(negedge clk);
        end
        assert (!busy && error_code==0 && beats==2*((k+3)/4));
        for (int i=0; i<32; i+=8) begin
            mem_req=1; mem_addr=16'('h4000+i);
            @(negedge clk);
            mem_req=0;
            for (int j=0; j<8; j++) begin
                c=i/16*4+j%4;
                sum=-7;
                if ((i+j)%16<4) begin
                    sum+=c+1;
                    for (int p=0; p<k; p++) sum+=x(p,c,19);
                end
                got=int'($signed(mem_rdata[j*8+:8]));
                assert (got==sum)
                    else $fatal(1,"pool K=%0d byte=%0d got %0d expected %0d",k,i+j,got,sum);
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
        narrow(5,1,1);
        narrow(5,1,0);
        narrow(3,3,0);
        for (int k=5; k<=8; k++) pooling(k);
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
        $display("PASS dense tails, extreme products, width-5 depthwise, abort, pool tails, row streaming, eviction, masked writes and refresh");
        $finish;
    end
endmodule
