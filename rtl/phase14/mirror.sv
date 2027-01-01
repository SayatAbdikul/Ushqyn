// Banked operands, 4x4 arithmetic array and four requantizers. The caller
// supplies word addresses and discards padded output lanes.
module phase7_tile #(
    parameter integer ACC_BITS = 21,
    parameter integer WEIGHT_DEPTH = 2048,
    parameter bit OVERLAP = 1
) (
    input  logic clk, rst_n, flush,
    output logic busy,
    input  logic load_valid, load_weight,
    output logic load_ready,
    input  logic [11:0] load_addr,
    input  logic [63:0] load_data,
    input  logic mem_req, mem_wr,
    input  logic [11:0] mem_addr,
    input  logic [63:0] mem_wdata,
    input  logic [7:0] mem_wstrb,
    output logic [63:0] mem_rdata,
    input  logic wide, narrow, compute, launch, sparse_mode, single_pixel,
    input logic strip_valid,
    input logic [11:0] strip_addr,
    input logic [63:0] strip_data,
    input  logic [10:0] sp_base,
    input  logic [8:0] sp_end,
    input  logic [4:0] sp_groups,
    input  logic sp_kws, sp_stem,
    input  logic [5:0] last_group,
    output logic [5:0] param_group,
    input  logic [7:0] in_sides,
    input  logic [2:0] read_xor, write_xor,
    input  logic in_valid, in_first, in_last, in_depthwise,
    output logic in_ready,
    input  logic [51:0] in_a_addr,
    input  logic [11:0] in_w_addr,
    input  logic [1:0] in_offset,
    input  logic [3:0] in_mask,
    input  logic [7:0] in_pad,
    input  logic [127:0] in_bias, in_multiplier,
    input  logic [23:0] in_shift,
    input  logic [31:0] in_zp,
    output logic out_valid,
    input  logic out_ready,
    output logic [3:0] out_index,
    output wire [31:0] out_value
);
    wire enabled = rst_n && !flush;
    localparam integer W_BITS = $clog2(WEIGHT_DEPTH);
    wire array_ready, array_valid, array_busy, post_ready;
    wire [3:0] index;
    wire signed [31:0] sum [0:3];
    wire sp_active, scan_valid, scan_first, scan_last;
    logic sp_valid, sp_first, sp_last;
    wire [7:0] scan_weights;
    wire [17:0] scan_x;
    wire [10:0] scan_row;
    logic [7:0] sp_rows;
    logic [17:0] sp_x;
    logic [6:0] post_valid;
    logic [3:0] completed;
    logic read_valid, read_final, packed_valid;
    assign busy = enabled && (|completed || read_valid || packed_valid ||
                              array_busy || sp_active || sp_valid || |post_valid);
    assign load_ready = enabled && (load_weight || !busy);
    wire write_store = load_valid && load_ready;

    // Choose one request per bank, in pixel order. For a conflict, keep
    // in_ready low. The producer holds its request through the last read.
    wire [3:0] wanted = in_mask & ~completed;
    logic [3:0] grant;
    logic [10:0] addr [0:3];
    wire [1:0] bank [0:3];
    // One-hot layouts toggle one bank bit. Codes 3 and 5 instead
    // distribute successive rows across four banks for halo reads.
    function automatic [1:0] bank_mask(input logic [10:0] row, input logic [2:0] code);
        case (code)
            3'd3: bank_mask = row[4:3];
            3'd5: bank_mask = row[5:4];
            default: bank_mask = {1'b0, |({row[3],row[2],row[0]} & code)};
        endcase
    endfunction
    for (genvar i=0; i<4; i=i+1) begin : decode
        // Swizzle the bank on alternating groups of four spatial positions.
        // Pitch 4 uses row bit 2, pitch 8 uses bit 3, odd pitch uses bit 0.
        assign bank[i] = in_a_addr[13*i+:2] ^ bank_mask(in_a_addr[13*i+2+:11],read_xor);
    end
    always_comb begin
        grant = wanted;
        for (integer i=0; i<4; i=i+1) begin
            for (integer j=0; j<4; j=j+1)
                if (j<i && wanted[j] && bank[j] == bank[i]) grant[i] = 0;
        end
        for (integer b=0; b<4; b=b+1) begin
            addr[b] = 0;
            for (integer i=3; i>=0; i=i-1)
                if (wanted[i] && bank[i] == b[1:0]) addr[b] = in_a_addr[13*i+2+:11];
        end
    end
    // Announce completion in parallel with priority selection. The
    // current read is final if no two remaining words share a bank.
    logic final_read;
    always_comb begin
        final_read = 1;
        for (integer i=1; i<4; i=i+1)
            for (integer j=0; j<i; j=j+1)
                if (wanted[i] && wanted[j] && bank[i] == bank[j]) final_read = 0;
    end
    wire pack_step = !packed_valid || array_ready;
    wire read_step = !read_valid || !read_final || pack_step;
    wire external_read = mem_req && !mem_wr;
    wire can_issue = read_step;
    wire issue = in_valid && can_issue;
    assign in_ready = can_issue && final_read;

    // Physical 32-bit words alternate banks. An activation upload writes
    // banks 0/1 or 2/3. A weight upload writes consecutive even/odd words.
    // Read operands through one synchronous read port per byte lane.
    // The external read port borrows this path when no tile is in flight.
    // Independent masked writes can run during computation. The controller
    // keeps their addresses disjoint from all remaining source reads.
    wire [31:0] a_data [0:3];
    wire [31:0] w_data [0:3];
    logic read_upper;
    always_ff @(posedge clk) if (!compute) read_upper <= mem_addr[0];
    assign mem_rdata = read_upper ? {a_data[3],a_data[2]} : {a_data[1],a_data[0]};
    wire load_a = write_store && !load_weight;
    wire [11:0] write_addr = load_a ? load_addr : mem_addr;
    wire [63:0] write_data = load_a ? load_data : mem_wdata;
    wire [1:0] write_mask = bank_mask(write_addr[11:1],write_xor);
    for (genvar b=0; b<4; b=b+1) begin : activations
        wire [10:0] read_address = !compute ? mem_addr[11:1] :
                                   sparse_mode ? scan_row : addr[b];
        for (genvar j=0; j<4; j=j+1) begin : bytes
            localparam integer IDX = 4*(b%2)+j;
            (* syn_ramstyle = "block_ram" *) logic [7:0] mem [0:2047];
            logic [7:0] value_out;
            wire wr = (write_addr[0] ^ write_mask[1]) == (b >= 2) &&
                      (load_a || (mem_req && mem_wr && (write_mask[0] ? mem_wstrb[IDX ^ 4] : mem_wstrb[IDX])));
            // Each half has independent write addressing. A pending
            // RGB word only uses banks outside the current result pair.
            wire fill = strip_valid && strip_addr[0]==(b>=2);
            wire [10:0] destination = fill ? strip_addr[11:1] : write_addr[11:1];
            wire [7:0] octet = fill ? strip_data[8*IDX+:8] : write_data[8*IDX+:8];
            always_ff @(posedge clk) begin
                if (wr || fill) mem[destination] <= octet;
                if (read_step) value_out <= mem[read_address];
            end
            assign a_data[b][j*8+:8] = value_out;
        end
    end
    phase14_sparse sparse (
        .single_pixel(single_pixel),
        .base(sp_base), .last_pair(sp_end), .groups(sp_groups),
        .kws(sp_kws), .stem(sp_stem), .last_block({1'b0,last_group[4]}),
        .clk(clk), .rst_n(rst_n), .flush(flush), .start(launch && sparse_mode),
        .step(read_step), .scan_row(scan_row), .scan_values({a_data[3],a_data[2],a_data[1],a_data[0]}),
        .active(sp_active), .valid(scan_valid), .first(scan_first), .last(scan_last),
        .weight_row(scan_weights), .x(scan_x)
    );
    // Isolate queue selection and rebasing from the memory address mux.
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) sp_valid<=0;
        else if (flush) sp_valid<=0;
        else if (read_step) sp_valid<=scan_valid;
    always_ff @(posedge clk) if (read_step) begin
        sp_first<=scan_first; sp_last<=scan_last;
        sp_x<=scan_x; sp_rows<=scan_weights;
    end

    // A sparse row contains 16 groups of four signed weights.
    // The compiler duplicates each group for two-pixel operations.
    // Dense operations still consume one 128-bit quarter per beat.
    logic [63:0] weight_q [0:7];
    // Each 64-bit bank occupies two 512 x 32 block RAMs. Sparse
    // weights need just 256 addresses. Mirror the upper four banks
    // into the unused half of the first four on each upload. Dense
    // reads then select between two operands instead of four.
    logic half_select;
    always_ff @(posedge clk) if (read_step) half_select<=in_w_addr[2];
    for (genvar b=0; b<8; b=b+1) begin : weights
        (* syn_ramstyle="block_ram" *) logic [63:0] mem [0:WEIGHT_DEPTH/4-1];
        wire wr = write_store && load_weight && load_addr[1:0]==b[1:0] &&
                  (b<4 || load_addr[2]);
        wire [W_BITS-3:0] row = sparse_mode ?
            {b>=4,in_w_addr[W_BITS],sp_rows[6:0]} :
            {in_w_addr[3],in_w_addr[W_BITS:4]};
        always_ff @(posedge clk) begin
            if (wr) mem[{load_addr[2],load_addr[W_BITS-1:3]}] <= load_data;
            if (read_step) weight_q[b] <= mem[row];
        end
    end
    for (genvar k=0;k<4;k=k+1) begin : quarters
        assign w_data[k]=weight_q[{1'b0,half_select,k>=2}][32*(k%2)+:32];
    end
    logic [17:0] read_x, pair_x;
    logic [383:0] high_weights;

    logic [3:0] read_grant, read_mask;
    logic [7:0] read_pad;
    logic [1:0] read_bank [0:3];
    logic [1:0] read_offset;
    logic [1:0] word_index;
    logic read_first, read_last, read_dw;
    logic packed_first, packed_last, packed_dw;
    logic [127:0] x, w;
    logic [127:0] dw, other, third;
    logic [7:0] sides;
    logic [31:0] adjacent;
    logic [1:0] packed_offset;
    wire stride_pair = narrow && |read_xor[2:1] && !read_xor[0];
    wire edges = read_dw && !narrow && read_offset==3;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            completed <= 0;
            read_valid <= 0;
            packed_valid <= 0;
        end else if (flush) begin
            completed <= 0;
            read_valid <= 0;
            packed_valid <= 0;
        end else begin
            if (issue) completed <= final_read ? 4'b0 : completed | grant;
            if (read_step) read_valid <= issue || sp_valid;
            if (pack_step) packed_valid <= read_valid && read_final;
        end
    end
    always_ff @(posedge clk) begin
        if (sp_valid && read_step) begin
            read_x <= sp_x;
            read_first <= sp_first;
            read_last <= sp_last;
            read_final <= 1;
            read_dw <= 0;
        end else if (issue) begin
            read_final <= final_read;
            read_grant <= grant;
            read_pad <= in_pad;
            read_mask <= in_mask;
            read_offset <= in_offset;
            sides <= in_sides;
            word_index <= in_w_addr[1:0];
            read_first <= in_first;
            read_last <= in_last;
            read_dw <= in_depthwise;
            for (integer i=0; i<4; i=i+1) read_bank[i] <= bank[i];
        end
        if (pack_step && read_valid && read_final) begin
            // Variant 0 is a single tap, 1 is pooling, 2 is a full
            // three-tap row and 3 is a pair of outer taps.
            packed_offset <= narrow ? 2'd2 : read_offset==2 ? 2'd0 : read_offset;
            adjacent <= w_data[word_index ^ 2'd1];
            w[31:0] <= (edges && !word_index[0]) ? adjacent : w_data[word_index];
            w[63:32] <= edges ? (word_index[0] ? adjacent : w_data[word_index]) : word_index[1] ? w_data[3] : w_data[1];
            w[127:64] <= wide ? {w_data[3],w_data[2]} : 64'b0;
            if (stride_pair) begin
                // Offset 0 seeds the left edge on the first block.
                // Offset 2 consumes centers, 3 consumes both sides.
                packed_offset <= read_offset==3 ? 2'd3 : 2'd0;
                w <= read_offset==3 ? {64'd0,w_data[2],w_data[0]} :
                     {96'd0,read_offset==2 ? w_data[1] : 32'd0};
            end else if (narrow) begin
                // The first beat only fills the halo registers.
                w <= read_first ? 128'b0 : {32'd0,w_data[2],w_data[0],w_data[1]};
            end
            if (sparse_mode) begin
                for (integer k=0; k<4; k=k+1) begin
                    w[k*32+:32] <= weight_q[2*k][31:0];
                    high_weights[k*32+:32] <= weight_q[2*k][63:32];
                    high_weights[128+k*32+:32] <= weight_q[2*k+1][31:0];
                    high_weights[256+k*32+:32] <= weight_q[2*k+1][63:32];
                end
            end
            packed_first <= read_first;
            packed_last <= read_last;
            packed_dw <= read_dw;
        end
    end
    // The aligned weight address is also the slot of the row edge.
    // Read the old edge and replace it with the last center of this
    // block. The first column always masks stale data, even after abort.
    logic [31:0] halo [0:3], sample [0:3];
    logic [5:0] edge_slot;
    (* syn_ramstyle="distributed_ram" *) logic [31:0] left_edge [0:63];
    wire cache_left = narrow && |read_xor;
    wire [31:0] left = cache_left ? left_edge[edge_slot] : halo[read_offset-2'd1];
    always_ff @(posedge clk) begin
        if (issue) edge_slot <= in_w_addr[7:2];
        if (pack_step && read_valid && read_final && cache_left &&
            (stride_pair ? read_offset!=2 : !read_first))
            left_edge[edge_slot] <= (stride_pair && read_offset==0) ? sample[0] : sample[3];
    end
    wire rgb_second = !read_dw && sides[0];
    wire rgb_tail = !read_dw && sides[1];
    for (genvar i=0; i<4; i=i+1) begin : gather
        // The previous vector retains four left pixels. Reuse them
        // for three right neighbors. The fourth comes from bank 0 or 2.
        logic [23:0] blue;
        localparam integer NEXT = (i+1)%4;
        wire [23:0] right_pixel = i==3 ? sample[0][23:0] :
            {x[64+8*NEXT+:8],x[32+8*NEXT+:8],x[8*NEXT+:8]};
        logic [31:0] held;
        wire [31:0] value = a_data[read_bank[i]];
        wire [31:0] word_data = !read_mask[i] ? {4{read_pad}} :
                                (read_grant[i] ? value : held);
        assign sample[i] = word_data;
        always_ff @(posedge clk) begin
            if (read_valid && !read_final && read_grant[i]) held <= value;
            if (pack_step && read_valid && read_final) begin
                if (stride_pair) begin
                    dw[32*i+:32] <= read_offset==3 ? (i==0 ? left : sample[(i+3)%4]) : word_data;
                    other[32*i+:32] <= word_data;
                end else if (narrow) begin
                    if (read_first) halo[i] <= word_data;
                    dw[32*i+:32] <= word_data;
                    other[32*i+:32] <= !sides[i] ? {4{read_pad}} :
                        i==0 ? left : sample[(i+3)%4];
                    third[32*i+:32] <= !sides[i+4] ? {4{read_pad}} :
                        i==3 ? halo[read_offset] : sample[(i+1)%4];
                end else if (edges) begin
                    dw[32*i+:32] <= !sides[i] ? {4{read_pad}} :
                                   i==0 ? word_data : dw[32*((i+3)%4)+:32];
                    other[32*i+:32] <= !sides[i+4] ? {4{read_pad}} :
                                   i==3 ? word_data : dw[32*((i+1)%4)+:32];
                end else dw[32*i+:32] <= (read_dw && read_offset==1 && !read_mask[i]) ? 32'd0 : word_data;
                x[64+8*i+:8] <= word_data[23:16];
                x[96+8*i+:8] <= word_data[31:24];
                x[8*i+:8] <= word_data[8*read_offset+:8];
                x[32+8*i+:8] <= read_offset[1] ? word_data[31:24] : word_data[15:8];
                if (rgb_second) begin
                    blue <= {right_pixel[23:16],blue[23:8]};
                    x[8*i+:8] <= sample[1+i/2][16*(i%2)+:8];
                    x[32+8*i+:8] <= sample[1+i/2][16*(i%2)+8+:8];
                    x[64+8*i+:8] <= right_pixel[7:0];
                    x[96+8*i+:8] <= right_pixel[15:8];
                end
                if (rgb_tail) begin
                    x[8*i+:8] <= blue[7:0];
                    x[32+8*i+:8] <= blue[15:8];
                    x[64+8*i+:8] <= blue[23:16];
                end
            end
        end
    end

    always_ff @(posedge clk) if (pack_step) pair_x<=read_x;
    phase7_array #(.ACC_BITS(ACC_BITS), .OVERLAP(OVERLAP)) array_i (
        .clk(clk), .rst_n(rst_n), .flush(flush), .busy(array_busy),
        .in_valid(packed_valid), .in_ready(array_ready),
        .in_first(packed_first), .in_last(packed_last), .in_depthwise(packed_dw),
        .sparse(sparse_mode), .pair_x(pair_x), .in_high(high_weights),
        .in_x(x), .in_w(w), .in_dw(dw),.in_other(other),.in_third(third),.variant(packed_offset),
        .out_valid(array_valid), .out_ready(out_ready), .out_index(index), .out_sum(sum[0]), .out_sum_odd(sum[1]),.out_sum2(sum[2]),.out_sum3(sum[3])
    );

    // The output order determines the next coefficient read. A synchronous
    // parameter RAM read started here feeds the next output directly. This
    // avoids carrying all 312 bits per block through a separate tag queue.
    logic [5:0] output_group;
    wire consume = array_valid && post_ready;
    wire pop = consume && index==12;
    wire [5:0] next_group = output_group==last_group ? 6'd0 : output_group+1'b1;
    // Each sparse block drains 16 words. Use all words of a
    // single pixel, or alternate two pixels with shared coefficients.
    logic [4:0] sparse_word;
    wire [4:0] next_sparse = !consume ? sparse_word :
        sparse_word=={last_group[4],4'hf} ? 5'd0 : sparse_word+1'b1;
    wire useful = array_valid && (!sparse_mode || !single_pixel || sparse_word<=last_group[4:0]);
    assign param_group = sparse_mode ? (single_pixel ? {1'b0,next_sparse} : {2'b0,next_sparse[4:1]}) :
                         pop ? next_group : output_group;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            output_group <= 0; sparse_word<=0;
            post_valid <= 0;
        end else if (flush || launch) begin
            output_group <= 0; sparse_word<=0;
            post_valid <= 0;
        end else begin
            if (pop) output_group <= next_group;
            sparse_word<=next_sparse;
            if (post_ready) post_valid <= {post_valid[5:0],useful};
        end
    end
    // All four lanes have identical valid/ready control. Lane zero carries
    // the shared handshake. Keep the same channel order as the scalar ABI.
    wire [3:0] lane_ready, lane_valid;
    assign post_ready = lane_ready[0];
    assign out_valid = lane_valid[0];
    for (genvar n=0; n<4; n=n+1) begin : requantize
        phase7_post post_i (
            .clk(clk), .rst_n(rst_n), .flush(flush),
            .in_valid(useful), .in_ready(lane_ready[n]), .in_sum(sum[n]),
            .in_bias(in_bias[32*n+:32]), .in_multiplier(in_multiplier[32*n+:32]),
            .in_shift(in_shift[6*n+:6]), .in_zp(in_zp[8*n+:8]),
            .out_valid(lane_valid[n]), .out_ready(out_ready), .out_value(out_value[n*8+:8])
        );
    end
    logic [3:0] indices [0:6];
    always_ff @(posedge clk) if (post_ready) begin
        indices[0] <= index;
        for (integer j=1; j<7; j=j+1) indices[j] <= indices[j-1];
    end
    assign out_index = indices[6];

    // synthesis translate_off
    initial if (WEIGHT_DEPTH != 1024 && WEIGHT_DEPTH != 2048)
        $fatal(1, "Unsupported weight depth");
    always @(posedge clk) begin
        if (write_store && load_weight && |load_addr[11:W_BITS]) $fatal(1, "Weight upload outside SRAM");
        if (issue && ({20'b0,in_w_addr} >= 2*WEIGHT_DEPTH)) $fatal(1, "Weight read outside SRAM");
        if (issue && write_store && load_weight && load_addr[W_BITS-1] == in_w_addr[W_BITS])
            $fatal(1, "Concurrent read and write to active weight page");
        if (enabled && issue && (!compute || load_a || external_read)) $fatal(1, "Operand port ownership");
        if (load_a && mem_req && mem_wr) $fatal(1, "Two activation writes");
        if (external_read && read_valid && !read_step) $fatal(1, "External read would lose operands");
        if (issue && wide && !in_depthwise && (in_w_addr[1] || in_offset[1])) $fatal(1,"wide alignment");
        if (issue && !in_depthwise && (in_w_addr[0] || in_offset[0]))
            $fatal(1, "Dense pair is misaligned");
        if (enabled && out_ready != post_ready) $fatal(1,"Postprocessor stall");
        if (enabled && sp_active && (!sparse_mode || !compute || !read_step || issue))
            $fatal(1, "Sparse port or drain conflict");
        if (enabled && strip_valid && mem_req && (mem_addr[0]^write_mask[1])==strip_addr[0])
            $fatal(1, "Overlapping input and output writes");
        if (enabled && sp_valid && sp_rows[7] && |sp_x) $fatal(1, "Sparse row overflow");
        if (enabled && sp_valid && write_store && load_weight && load_addr[W_BITS-1]==in_w_addr[W_BITS])
            $fatal(1, "Concurrent sparse access to active weight page");
        if (enabled && (lane_valid != {4{lane_valid[0]}} || lane_ready != {4{lane_ready[0]}}))
            $fatal(1, "Requantizers out of step");
        if (enabled && out_valid != post_valid[6]) $fatal(1, "Output tag desynchronized");
    end
    // synthesis translate_on
endmodule
