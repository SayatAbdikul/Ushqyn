// Replay independent activation rows and expected (weight row, x) pairs.
// The scanner sees a synchronous 128-bit RAM and deterministic stalls.
module sparse_tb;
    bit clk, rst_n, flush, start, step;
    bit [10:0] base;
    bit [4:0] groups;
    bit [1:0] last_block;
    bit [8:0] last_pair;
    bit single_pixel, kws, stem;
    logic [10:0] scan_row;
    logic [127:0] scan_values;
    logic active, valid, first, last;
    logic [7:0] weight_row;
    logic [17:0] x;
    logic [127:0] ram [0:2047];
    integer fd, num_cases, rows;

    phase14_sparse dut (.*);
    always #1 clk=!clk;
    always_ff @(posedge clk) begin
        if (dut.scanning)
            assert (scan_row >= base && int'(scan_row) < int'(base)+rows)
                else $fatal(1, "read outside activation rows");
        scan_values<=ram[scan_row];
    end
    initial #2000000 $fatal(1, "Timeout");

    task automatic launch;
        start=1;
        @(negedge clk);
        start=0;
        assert(active);
    endtask

    task automatic run_case(input int id);
        integer channels, pixels, blocks, single_mode, keyword, first_layer, beats;
        integer expected_row, expected_x, expected_first, expected_last;
        integer cycles, seen;
        bit held;
        logic [27:0] stalled;
        assert ($fscanf(fd,"%d %d %d %d %d %d %d %d",channels,pixels,blocks,
                single_mode,keyword,first_layer,rows,beats)==8);
        groups=5'(channels/4);
        last_pair=9'(pixels/2-1);
        last_block=2'(blocks-1);
        single_pixel=single_mode[0]; kws=keyword[0]; stem=first_layer[0];
        base=11'(id*7+11);
        assert (int'(base)+rows<=2048);
        for (int i=0;i<rows;i++) begin
            logic [127:0] word_data;
            assert ($fscanf(fd,"%h",word_data)==1);
            ram[int'(base)+i]=word_data;
        end

        // Abort during a scan, during enqueue, or while consuming a page.
        step=1;
        launch();
        repeat ((id%3==0) ? 1 : (id%3==1) ? channels/4+1 : channels/4+13)
            @(negedge clk);
        flush=1;
        @(negedge clk);
        flush=0;
        assert (!active && !valid);
        launch();
        cycles=0; seen=0; held=0;
        while (active) begin
            step=(cycles%5!=0) && (cycles%11>1);
            if (held) assert (valid && {first,last,weight_row,x}==stalled);
            held=valid && !step;
            stalled={first,last,weight_row,x};
            if (valid && step) begin
                assert (seen < beats);
                assert ($fscanf(fd,"%d %d %d %d",expected_row,expected_x,
                                expected_first,expected_last)==4);
                assert ((expected_row<0 || weight_row==expected_row[7:0]) &&
                        x==expected_x[17:0] && first==expected_first[0] &&
                        last==expected_last[0]) else
                    $fatal(1,"case %0d beat %0d expected row %0d x %0d got %0d %0d",
                           id,seen,expected_row,expected_x,weight_row,x);
                seen++;
            end
            cycles++;
            @(negedge clk);
        end
        assert (!held && seen==beats) else $fatal(1,"case %0d short scan %0d/%0d",id,seen,beats);
    endtask

    initial begin
        fd=$fopen("cases.txt","r");
        assert (fd!=0 && $fscanf(fd,"%d",num_cases)==1);
        repeat(3) @(negedge clk);
        rst_n=1;
        for (int i=0;i<num_cases;i++) run_case(i);
        $fclose(fd);
        $finish;
    end
endmodule
