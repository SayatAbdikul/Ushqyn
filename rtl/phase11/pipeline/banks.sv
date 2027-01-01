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
    input  logic wide, narrow, compute,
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
    logic [2:0] tags;
    wire tag_full = tags == 4;
    logic [6:0] post_valid;
    logic [3:0] completed;
    logic read_valid, read_final, packed_valid;
    assign busy = enabled && (|completed || read_valid || packed_valid ||
                              array_busy || |tags || |post_valid);
    assign load_ready = enabled && (load_weight || !busy);
    wire write_store = load_valid && load_ready;

    // Choose one request per bank, in pixel order. For a conflict, keep
    // in_ready low. The producer holds its request through the last read.
    wire [3:0] wanted = in_mask & ~completed;
    logic [3:0] grant;
    logic [10:0] addr [0:3];
    wire [1:0] bank [0:3];
    for (genvar i=0; i<4; i=i+1) begin : decode
        // Swizzle the bank on alternating groups of four spatial positions.
        // Pitch 4 uses row bit 2, pitch 8 uses bit 3, odd pitch uses bit 0.
        wire [2:0] bits_i = {in_a_addr[13*i+5],in_a_addr[13*i+4],in_a_addr[13*i+2]};
        assign bank[i] = in_a_addr[13*i+:2] ^ {1'b0, |(bits_i & read_xor)};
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
    wire can_issue = read_step && (!in_last || !tag_full);
    wire issue = in_valid && can_issue;
    assign in_ready = can_issue && final_read;

    // Physical 32-bit words alternate banks. An activation upload writes
    // banks 0/1 or 2/3. A weight upload writes consecutive even/odd words.
    // Read operands through one synchronous read port per byte lane.
    // The external read port borrows this path when no tile is in flight.
    // Independent masked writes can run during computation. The controller
    // keeps their addresses disjoint from all remaining source reads.
    wire [31:0] a_data [0:3];
    logic [31:0] w_data [0:3];
    logic read_upper;
    always_ff @(posedge clk) if (!compute) read_upper <= mem_addr[0];
    assign mem_rdata = read_upper ? {a_data[3],a_data[2]} : {a_data[1],a_data[0]};
    wire load_a = write_store && !load_weight;
    wire [11:0] write_addr = load_a ? load_addr : mem_addr;
    wire [63:0] write_data = load_a ? load_data : mem_wdata;
    wire swap_halves = |({write_addr[4],write_addr[3],write_addr[1]} & write_xor);
    for (genvar b=0; b<4; b=b+1) begin : activations
        wire [10:0] read_address = !compute ? mem_addr[11:1] : addr[b];
        for (genvar j=0; j<4; j=j+1) begin : bytes
            localparam integer IDX = 4*(b%2)+j;
            (* syn_ramstyle = "block_ram" *) logic [7:0] mem [0:2047];
            logic [7:0] value_out;
            wire wr = write_addr[0] == (b >= 2) &&
                      (load_a || (mem_req && mem_wr && (swap_halves ? mem_wstrb[IDX ^ 4] : mem_wstrb[IDX])));
            always_ff @(posedge clk) begin
                if (wr) mem[write_addr[11:1]] <= write_data[8*IDX+:8];
                if (read_step) value_out <= mem[read_address];
            end
            assign a_data[b][j*8+:8] = value_out;
        end
    end
    // A DMA beat fills either the low or high two banks. Read all four
    // in parallel. The page select remains the high address bit.
    for (genvar b=0; b<4; b=b+1) begin : weights
        (* syn_ramstyle = "block_ram" *) logic [31:0] mem [0:WEIGHT_DEPTH/2-1];
        wire wr = write_store && load_weight && load_addr[0]==(b>=2);
        // Independent read and write ports. The page bit changes at launch.
        always_ff @(posedge clk) begin
            if (wr) mem[load_addr[W_BITS-1:1]] <= load_data[32*(b%2)+:32];
            if (read_step) w_data[b] <= mem[in_w_addr[W_BITS:2]];
        end
    end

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
            if (read_step) read_valid <= issue;
            if (pack_step) packed_valid <= read_valid && read_final;
        end
    end
    always_ff @(posedge clk) begin
        if (issue) begin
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
            if (narrow) begin
                // The first beat only fills the halo registers.
                w <= read_first ? 128'b0 : {32'd0,w_data[2],w_data[0],w_data[1]};
            end
            packed_first <= read_first;
            packed_last <= read_last;
            packed_dw <= read_dw;
        end
    end
    logic [31:0] halo [0:3], sample [0:3];
    for (genvar i=0; i<4; i=i+1) begin : gather
        logic [31:0] held;
        wire [31:0] value = a_data[read_bank[i]];
        wire [31:0] word_data = !read_mask[i] ? {4{read_pad}} :
                                (read_grant[i] ? value : held);
        assign sample[i] = word_data;
        always_ff @(posedge clk) begin
            if (read_valid && !read_final && read_grant[i]) held <= value;
            if (pack_step && read_valid && read_final) begin
                if (narrow) begin
                    if (read_first) halo[i] <= word_data;
                    dw[32*i+:32] <= word_data;
                    other[32*i+:32] <= !sides[i] ? {4{read_pad}} :
                        i==0 ? halo[read_offset-2'd1] : sample[(i+3)%4];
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
            end
        end
    end

    phase7_array #(.ACC_BITS(ACC_BITS), .OVERLAP(OVERLAP)) array_i (
        .clk(clk), .rst_n(rst_n), .flush(flush), .busy(array_busy),
        .in_valid(packed_valid), .in_ready(array_ready),
        .in_first(packed_first), .in_last(packed_last), .in_depthwise(packed_dw),
        .in_x(x), .in_w(w), .in_dw(dw),.in_other(other),.in_third(third),.variant(packed_offset),
        .out_valid(array_valid), .out_ready(out_ready), .out_index(index), .out_sum(sum[0]), .out_sum_odd(sum[1]),.out_sum2(sum[2]),.out_sum3(sum[3])
    );

    // Four sets of four per-channel parameters. The final input beat owns
    // a set until its sixteenth sum enters the output pipeline.
    wire [77:0] params [0:3];
    logic [1:0] rd, wr_ptr;
    wire push = in_valid && in_ready && in_last;
    wire pop = array_valid && post_ready && index == 12;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            tags <= 0;
            rd <= 0;
            wr_ptr <= 0;
            post_valid <= 0;
        end else if (flush) begin
            tags <= 0;
            rd <= 0;
            wr_ptr <= 0;
            post_valid <= 0;
        end else begin
            if (push) wr_ptr <= wr_ptr + 1'b1;
            if (pop) rd <= rd + 1'b1;
            if (push != pop) tags <= push ? tags + 1'b1 : tags - 1'b1;
            if (post_ready) post_valid <= {post_valid[5:0],array_valid};
        end
    end
    for (genvar c=0; c<4; c=c+1) begin : parameters
        logic [77:0] pair [0:3];
        always_ff @(posedge clk) if (push)
            pair[wr_ptr] <= {in_zp[8*c+:8],in_shift[6*c+:6],
                             in_multiplier[32*c+:32],in_bias[32*c+:32]};
        assign params[c] = pair[rd];
    end
    // All four lanes have identical valid/ready control. Lane zero carries
    // the shared handshake. Keep the same channel order as the scalar ABI.
    wire [3:0] lane_ready, lane_valid;
    assign post_ready = lane_ready[0];
    assign out_valid = lane_valid[0];
    for (genvar n=0; n<4; n=n+1) begin : requantize
        wire [77:0] param_word = params[n];
        phase7_post post_i (
            .clk(clk), .rst_n(rst_n), .flush(flush),
            .in_valid(array_valid), .in_ready(lane_ready[n]), .in_sum(sum[n]),
            .in_bias(param_word[31:0]), .in_multiplier(param_word[63:32]),
            .in_shift(param_word[69:64]), .in_zp(param_word[77:70]),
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
        if (enabled && array_valid && tags == 0) $fatal(1, "Parameter queue empty");
        if (enabled && (lane_valid != {4{lane_valid[0]}} || lane_ready != {4{lane_ready[0]}}))
            $fatal(1, "Requantizers out of step");
        if (enabled && out_valid != post_valid[6]) $fatal(1, "Output tag desynchronized");
    end
    // synthesis translate_on
endmodule
