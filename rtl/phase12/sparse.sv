// Two-pixel, eight-output pointwise issue for the KWS 25 x 5 x 64 tensor.
// Input starts at row 0. Read two 32-bit words from the activation banks
// each cycle, then compact the live channels into four independent queues.
// A channel survives if either pixel differs from its zero point (-128).
// One page streams to the array while the other page scans the next pair.
module phase12_sparse (
    input  logic clk, rst_n, flush, start, step,
    output logic [8:0] scan_row,
    input  logic [127:0] scan_values,
    output logic active, valid, first, last,
    output logic [27:0] weight_row,
    output logic [63:0] x
);
    logic scanning, response, full;
    logic [5:0] fill_pair;
    logic [3:0] position, returned;
    logic page;
    logic [2:0] group;
    logic [3:0] term;
    logic [4:0] count [0:3], length [0:3];
    wire [3:0] finished;
    wire [4:0] next_term = {1'b0,term} + 5'd1;
    wire advance = valid && step;
    wire retire = advance && last && group==7;
    wire swap = full && (!valid || retire);
    assign scan_row = {fill_pair[5:1],position};
    assign active = scanning || response || full || valid;
    assign first = term==0;
    // Four drain cycles per block, even if all the channels are zero.
    assign last = term>=3 && &finished;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid<=0; scanning<=0; response<=0; full<=0;
        end else if (flush) begin
            valid<=0; scanning<=0; response<=0; full<=0;
        end else if (start) begin
            valid<=0; scanning<=1; response<=0; full<=0;
        end else begin
            response<=scanning;
            if (scanning && position==15) scanning<=0;
            if (response && returned==15) full<=1;
            if (retire) valid<=0;
            if (swap) begin
                valid<=1; full<=0; scanning<=fill_pair!=63;
            end
        end
    end

    always_ff @(posedge clk) begin
        returned<=position;
        if (start) begin
            page<=0; fill_pair<=0; position<=0; term<=0; group<=0;
        end else begin
            if (scanning) position<=position+1'b1;
            if (swap) begin
                fill_pair<=fill_pair+1'b1;
                page<=!page;
            end
            if (advance) begin
                if (last) begin
                    term<=0; group<=group+1'b1;
                end else term<=term+1'b1;
            end
        end
    end

    wire [63:0] pair_words = fill_pair[0] ? scan_values[127:64] : scan_values[63:0];
    for (genvar l=0; l<4; l=l+1) begin : queues
        // Add 128 by flipping the high bit. Ignore stored padding even if
        // the preceding depthwise bias produced a nonzero padded output.
        wire [7:0] v0 = fill_pair==63 ? 8'd0 : pair_words[l*8+:8]^8'h80;
        wire [7:0] v1 = fill_pair>=62 ? 8'd0 : pair_words[32+l*8+:8]^8'h80;
        wire keep = response && |{v1,v0};
        (* syn_ramstyle = "distributed_ram" *) logic [19:0] fifo [0:31];
        always_ff @(posedge clk) begin
            if (keep) fifo[{page,count[l][3:0]}]<={returned,v1,v0};
            if (swap) length[l]<=count[l];
            if (start || swap) count[l]<=0;
            else if (keep) count[l]<=count[l]+1'b1;
        end
        wire [19:0] item = fifo[{!page,term}];
        assign finished[l] = next_term>=length[l];
        assign x[16*l+:16] = {1'b0,term}<length[l] ? item[15:0] : 16'd0;
        assign weight_row[7*l+:7] = {item[19:16],group};
    end

    // synthesis translate_off
    always @(posedge clk) if (rst_n && !flush) begin
        if (start && active) $fatal(1, "Overlapping sparse launches");
        if (retire && !full && fill_pair!=0) $fatal(1, "Sparse scan overrun");
    end
    // synthesis translate_on
endmodule
