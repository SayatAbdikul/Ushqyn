// Either one pixel x 64 outputs or two pixels x 32 outputs per issue.
// A page holds the four compacted lists for one pixel or pair. The other
// page drains in lane order. Both modes read the same packed activations.
module phase14_sparse (
    input logic clk, rst_n, flush, start, step,
    input logic [10:0] base,
    input logic [4:0] groups,   // input channels divided by four
    input logic [1:0] last_block,
    input logic [8:0] last_pair,
    input logic kws, stem, single_pixel,
    output logic [10:0] scan_row,
    input logic [127:0] scan_values,
    output logic active, valid, first, last,
    output logic [7:0] weight_row,
    output logic [17:0] x
);
    logic scanning, response, enqueue, full, page, odd;
    logic [8:0] fill_pair;
    logic [10:0] row_base;
    logic [4:0] position, returned, channel_group;
    logic [1:0] block_id;
    logic [5:0] weight_base;
    logic [6:0] term;
    logic [4:0] count [0:3], length [0:3], index;
    logic [1:0] lane, first_lane;
    logic [3:0] live;
    wire advance = valid && step;
    wire retire = advance && last && block_id==last_block;
    wire swap = full && (!valid || retire);
    wire [3:0] after_lane = live & (4'b1110 << lane);
    wire [4:0] next_index = index+1'b1;
    wire end_lane = next_index>=length[lane];
    wire done = end_lane && ! (|after_lane);
    function automatic [1:0] select_lane(input logic [3:0] mask);
        select_lane = mask[0] ? 2'd0 : mask[1] ? 2'd1 : mask[2] ? 2'd2 : 2'd3;
    endfunction
    assign active = scanning || response || enqueue || full || valid;
    assign first = term==0;
    assign last = term>=15 && done;
    wire [3:0] present;
    // KWS stride two. A pair advances by four columns of a
    // 10-column input. Column eight crosses the row boundary. A
    // replicated four-byte halo avoids a second SRAM read for it.
    logic [2:0] column;
    wire [63:0] packed_pair = fill_pair[0] ? scan_values[127:64] : scan_values[63:0];
    wire [63:0] windows = 64'(scan_values >> {column,4'b0});
    wire [63:0] pair_words = stem ?
        {column[2] ? windows[63:32] : windows[47:16],windows[31:0]} : packed_pair;
    // Keep the same row and column until both pixels have been scanned.
    // The final KWS pair is entirely padding. Reuse the last valid window.
    wire advance_pair = !single_pixel || odd;
    wire [10:0] increment = stem ? (column>=3 && fill_pair<62 ? 11'd2 : 11'd0) :
                                    fill_pair[0] ? {6'd0,groups} : 11'd0;
    wire [10:0] next_row = row_base + (advance_pair ? increment : 11'd0);
    // Register the bank and window selection before the zero test. This
    // cuts the path from block RAM through the queue write enable.
    logic [63:0] words;
    always_ff @(posedge clk) begin
        words <= pair_words;
        channel_group <= returned;
    end
    wire [20:0] item [0:3];
    for (genvar l=0;l<4;l=l+1) begin : queues
        // Original KWS has 125 real pixels. The last three padding
        // slots must read as the quantized zero, regardless of memory.
        wire [7:0] zero = stem ? 8'd83 : 8'd128;
        wire [7:0] left = kws && fill_pair==63 ? zero : words[8*l+:8];
        wire [7:0] right = kws && fill_pair>=62 ? zero : words[32+8*l+:8];
        wire [7:0] a = odd ? right : left;
        // The two-pixel kernels have at most 60 input channels.
        // Only their second byte needs a second store, with 16 slots
        // per lane on each page. Single-pixel kernels use up to 27.
        wire keep = enqueue && (a!=zero || (!single_pixel && right!=zero));
        (* syn_ramstyle="distributed_ram" *) logic [12:0] fifo [0:63];
        (* syn_ramstyle="distributed_ram" *) logic [7:0] mate [0:31];
        always_ff @(posedge clk) begin
            if (keep) begin
                fifo[{page,count[l]}]<={channel_group,a};
                mate[{page,count[l][3:0]}]<=right;
            end
            if (swap) length[l]<=count[l];
            if (start || swap) count[l]<=0;
            else if (keep) count[l]<=count[l]+1'b1;
        end
        wire [12:0] head = fifo[{!page,index}];
        assign item[l]={head[12:8],mate[{!page,index[3:0]}],head[7:0]};
        assign present[l]=|count[l];
    end
    wire [20:0] selected = item[lane];
    wire [5:0] wgroup = weight_base + {1'b0,selected[20:16]};
    wire [8:0] zero_point = stem ? 9'd83 : 9'h180;
    wire [8:0] a0 = {selected[7],selected[7:0]}-zero_point;
    wire [8:0] a1 = {selected[15],selected[15:8]}-zero_point;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid<=0; scanning<=0; response<=0; enqueue<=0; full<=0;
        end else if (flush) begin
            valid<=0; scanning<=0; response<=0; enqueue<=0; full<=0;
        end else if (start) begin
            valid<=0; scanning<=1; response<=0; enqueue<=0; full<=0;
        end else begin
            response<=scanning;
            enqueue<=response;
            if (scanning && position+1'b1==groups) scanning<=0;
            if (enqueue && channel_group+1'b1==groups) full<=1;
            if (retire) valid<=0;
            if (swap) begin
                valid<=1; full<=0; scanning<=!advance_pair || fill_pair!=last_pair;
            end
        end
    end
    always_ff @(posedge clk) begin
        returned<=position;
        if (start) begin
            page<=0; odd<=0; fill_pair<=0; position<=0; term<=0; block_id<=0;
            row_base<=base; column<=0; scan_row<=base; weight_base<=0; index<=0;
        end else begin
            if (scanning) begin
                position<=position+1'b1;
                scan_row<=scan_row+1'b1;
            end
            if (advance) begin
                if (last) begin
                    term<=0; index<=0; lane<=first_lane;
                    if (retire) begin block_id<=0; weight_base<=0; end
                    else begin
                        block_id<=block_id+1'b1;
                        weight_base<=weight_base+{1'b0,groups};
                    end
                end else begin
                    term<=term+1'b1;
                    if (!end_lane) index<=next_index;
                    else if (|after_lane) begin
                        lane<=select_lane(after_lane); index<=0;
                    end else index<=length[lane];
                end
            end
            if (swap) begin
                odd<=!advance_pair; page<=!page;
                if (advance_pair) begin
                    fill_pair<=fill_pair+1'b1;
                    column<=column>=3 ? column-3'd3 : column+3'd2;
                end
                position<=0; index<=0; live<=present;
                lane<=select_lane(present); first_lane<=select_lane(present);
                scan_row<=next_row;
                row_base<=next_row;
            end
        end
    end
    assign weight_row={wgroup,lane};
    assign x = index < length[lane] ? {single_pixel ? a0 : a1,a0} : 18'd0;
    // synthesis translate_off
    always @(posedge clk) if (rst_n && start && !single_pixel && groups>15)
        $fatal(1, "Paired scanner row is too long");
    // synthesis translate_on
endmodule
