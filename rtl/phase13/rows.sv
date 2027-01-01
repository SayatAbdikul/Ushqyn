// One live input channel feeds two pixels by 32 outputs per clock.
// The four lists are built in parallel. Walk them in sequence to remove
// the lockstep bank stalls of Phase 12. Pages alternate between the scanner
// and the consumer. Inputs are stored four pixels by four channels per row.
module phase13_sparse (
    input logic clk, rst_n, flush, start, step,
    input logic [10:0] base,
    input logic [4:0] groups,   // input channels divided by four
    input logic [1:0] last_block,
    input logic [8:0] last_pair,
    input logic kws, stem,
    output logic [10:0] scan_row,
    input logic [127:0] scan_values,
    output logic active, valid, first, last,
    output logic [7:0] weight_row,
    output logic [17:0] x
);
    logic scanning, response, full, page;
    logic [8:0] fill_pair;
    logic [10:0] row_base;
    logic [4:0] position, returned;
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
    assign active = scanning || response || full || valid;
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
    wire [10:0] next_row = row_base + (stem ? (column>=3 ? 11'd2 : 11'd0) :
                                         fill_pair[0] ? {6'd0,groups} : 11'd0);
    wire [20:0] item [0:3];
    for (genvar l=0;l<4;l=l+1) begin : queues
        // Original KWS has 125 real pixels. The last three padding
        // slots must read as the quantized zero, regardless of memory.
        wire [7:0] zero = stem ? 8'd83 : 8'd128;
        wire [7:0] a = kws && fill_pair==63 ? zero : pair_words[8*l+:8];
        wire [7:0] b = kws && fill_pair>=62 ? zero : pair_words[32+8*l+:8];
        wire keep = response && (a!=zero || b!=zero);
        (* syn_ramstyle="distributed_ram" *) logic [20:0] fifo [0:63];
        always_ff @(posedge clk) begin
            if (keep) fifo[{page,count[l]}]<={returned,b,a};
            if (swap) length[l]<=count[l];
            if (start || swap) count[l]<=0;
            else if (keep) count[l]<=count[l]+1'b1;
        end
        assign item[l]=fifo[{!page,index}];
        assign present[l]=|count[l];
    end
    wire [20:0] selected = item[lane];
    wire [5:0] wgroup = weight_base + {1'b0,selected[20:16]};
    wire [8:0] zero_point = stem ? 9'd83 : 9'h180;
    wire [8:0] a0 = {selected[7],selected[7:0]}-zero_point;
    wire [8:0] a1 = {selected[15],selected[15:8]}-zero_point;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid<=0; scanning<=0; response<=0; full<=0;
        end else if (flush) begin
            valid<=0; scanning<=0; response<=0; full<=0;
        end else if (start) begin
            valid<=0; scanning<=1; response<=0; full<=0;
        end else begin
            response<=scanning;
            if (scanning && position+1'b1==groups) scanning<=0;
            if (response && returned+1'b1==groups) full<=1;
            if (retire) valid<=0;
            if (swap) begin
                valid<=1; full<=0; scanning<=fill_pair!=last_pair;
            end
        end
    end
    always_ff @(posedge clk) begin
        returned<=position;
        if (start) begin
            page<=0; fill_pair<=0; position<=0; term<=0; block_id<=0;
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
                fill_pair<=fill_pair+1'b1; page<=!page;
                position<=0; index<=0; live<=present;
                lane<=select_lane(present); first_lane<=select_lane(present);
                scan_row<=next_row;
                row_base<=next_row;
                column<=column>=3 ? column-3'd3 : column+3'd2;
            end
        end
    end
    assign weight_row={wgroup,lane};
    assign x = index < length[lane] ? {a1,a0} : 18'd0;
endmodule
