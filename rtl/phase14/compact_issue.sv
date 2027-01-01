// Generate one phase7_tile request per accepted beat. Hold cfg stable from
// start through the final handshake. Addresses are 32-bit word indices.
// Four neighboring spatial outputs share a reduction and an OC4 group.
// The caller checks tile capacities, geometry and even-padded weight rows.
module phase7_issue #(
    parameter integer A_BITS = 13,
    parameter integer W_BITS = 12
) (
    input logic clk, rst_n, flush, start,
    input logic [127:0] cfg,
    input logic [31:0] geometry,
    input logic [11:0] input_limit,
    output logic busy, in_valid,
    input logic in_ready,
    output logic in_first, in_last, in_depthwise,
    output logic [4*A_BITS-1:0] in_a_addr,
    output logic [W_BITS-1:0] in_w_addr,
    output logic [1:0] in_offset,
    output logic [3:0] in_mask,
    output logic [7:0] in_pad, in_sides,
    output logic [5:0] group_index
);
    localparam integer B = A_BITS-2;
    typedef enum logic [1:0] {IDLE, SIZE, FILL, ISSUE} state_t;
    state_t state;
    wire dw = cfg[7:0] == 1;
    wire pool = cfg[7:0] == 2;
    wire stride2 = cfg[15:8] == 2;
    wire [7:0] pt = cfg[23:16], pl = cfg[31:24];
    wire [7:0] groups = cfg[39:32], oc_groups = cfg[47:40];
    wire [7:0] ih = cfg[55:48], iw = cfg[63:56];
    wire [7:0] ow = cfg[79:72];
    logic first_column, queued_first;
    logic [1:0] tx, ty, tap_bank;
    wire stride_pair = cfg[127] && dw && stride2;
    wire reuse = stride_pair || (dw && !stride2 && iw==ow && iw>=4 && cfg[88:80]==9);
    // With five columns the right halo word of one row is also
    // the left halo of the next row. Fetch all four halos together.
    wire narrow = cfg[127] && dw;
    wire cache_left = narrow && cfg[121];
    wire shared_row = cfg[127] && !dw;
    // A stride-two row starts with one extra read for the left
    // edge. All later blocks use the previous block's right edge.
    wire fill_edge = first_column && tx==0;
    wire right_taps = first_column ? tx==2 : tx==1;
    wire [8:0] k = narrow ? 9'd4 : reuse ? 9'd6 : cfg[88:80];
    wire [B-1:0] base = cfg[104+:B];
    wire [B-1:0] pitch = B'(groups);
    wire [A_BITS-1:0] pad_top = {{(A_BITS-8){pt[7]}},pt};
    wire [A_BITS-1:0] pad_left = {{(A_BITS-8){pl[7]}},pl};
    logic [10:0] pixels;
    logic [8:0] term;
    // Weights are padded to even K. Only rows padded to a multiple
    // of four may advance by four without crossing an OC4 boundary.
    wire wide = !in_depthwise && k[1]==k[0];
    wire [8:0] delta = pool ? 9'd4 : in_depthwise ? 9'd1 : wide ? 9'd4 : 9'd2;
    wire [8:0] next_term = term + delta;
    // The final reduction term is the last aligned multiple of delta.
    // Register both limits outside the address and block advance path.
    logic [8:0] last_term;
    logic [5:0] last_group;
    always_ff @(posedge clk) if (state == SIZE) begin
        last_term <= (k-1'b1) & ~(delta-1'b1);
        last_group <= oc_groups[5:0]-1'b1;
    end
    wire final_group = group_index == last_group;
    assign busy = state != IDLE && rst_n && !flush;
    // Wait before issuing a block. All later terms of this block are
    // covered by the same high address, including the right halo.
    logic window_ready;
    assign in_valid = state == ISSUE && (!shared_row || window_ready);
    assign in_depthwise = dw || pool;
    assign in_first = term == 0;
    assign in_last = stride_pair ? (first_column ? term==8 : term==5) : term==last_term;
    assign in_offset = stride_pair ? (fill_edge ? 2'd0 : right_taps ? 2'd3 : 2'd2) :
                       narrow ? term[1:0] : reuse ? {1'b1,term[0]} : pool ? 2'd1 : in_depthwise ? 2'b00 : term[1:0];
    assign in_pad = cfg[103:96];

    // The compiler supplies the pixel count and three pitch products.
    // pos is a bank index concatenated below its row offset. Advancing
    // across bank 3 increments the row by one complete channel pitch.
    logic [A_BITS-1:0] pos;
    logic [1:0] row_delta, line_jump;
    logic [B-1:0] next_line, next_line_carry;
    always_ff @(posedge clk) if (state == SIZE) begin
        row_delta <= iw[1:0] - (reuse ? 2'd0 : 2'd2);
        line_jump <= (iw[1:0]-ow[1:0]+1'b1) << stride2;
        next_line <= B'(geometry[31:26]);
        next_line_carry <= B'(geometry[31:26]) + pitch;
    end
    logic [7:0] ox;
    wire end_of_row = ox+1'b1 == ow;
    wire [2:0] bank_next = {1'b0,pos[1:0]} +
                           (end_of_row ? {1'b0,line_jump} : stride2 ? 3'd2 : 3'd1);
    wire [B-1:0] pos_step = end_of_row ? (bank_next[2] ? next_line_carry : next_line) :
                                         bank_next[2] ? pitch : B'(0);
    logic [9:0] x, y;
    logic [2:0] filled;
    logic [A_BITS-1:0] queued_pos [0:3], origin [0:3];
    logic [2:0] queued_x [0:3], queued_y [0:3], valid_x [0:3], valid_y [0:3];
    wire advance_pixel = (state == FILL || state == ISSUE) && dw && filled < 4;
    wire accept = in_valid && in_ready;
    wire next_block = accept && in_last && final_group;
    wire promote = (state == FILL || (next_block && dw)) && filled == 4;
    // Unsigned values at the top of the ten-bit range denote negative
    // coordinates. Addition wraps through zero when a tap enters the image.
    always_ff @(posedge clk) begin
        if (state == SIZE) begin
            ox <= 0;
            pos <= {-B'(geometry[17:11]),geometry[19:18]};
            x <= -pad_left[9:0];
            y <= -pad_top[9:0];
        end
        if (state == SIZE || promote) filled <= 0;
        else if (advance_pixel) filled <= filled+1'b1;
        if (advance_pixel) begin
            if (filled==0) queued_first <= ox==0;
            queued_pos[filled[1:0]] <= pos;
            pos <= {pos[A_BITS-1:2]+pos_step,bank_next[1:0]};
            for (integer j=0;j<3;j=j+1) begin
                queued_x[filled[1:0]][j] <= (x+10'(j)) < {2'b0,iw};
                queued_y[filled[1:0]][j] <= (y+10'(j)) < {2'b0,ih};
            end
            if (end_of_row) begin
                ox <= 0;
                x <= -pad_left[9:0];
                y <= y+(stride2 ? 10'd2 : 10'd1);
            end else begin
                ox <= ox+1'b1;
                x <= x+(stride2 ? 10'd2 : 10'd1);
            end
        end
        if (promote) begin
            first_column <= queued_first;
            for (integer i=0;i<4;i=i+1) begin
                origin[i] <= queued_pos[i];
                valid_x[i] <= queued_x[i];
                valid_y[i] <= queued_y[i];
            end
        end
    end

    // Advance one tap along the row or jump iw-2 positions after tap 2.
    // A carry out of the spatial bank adds one complete channel pitch.
    logic [B-1:0] tap_row, jump, dense_base;
    wire jump_now = stride_pair ? right_taps : narrow ? term != 0 : dw && (reuse ? term[0] : tx==2);
    wire [2:0] tap_step = {1'b0,tap_bank}+
                          (jump_now ? {1'b0,row_delta[1:0]} : reuse ? 3'd0 : 3'd1);
    wire [B-1:0] tap_carry = tap_row + pitch;
    wire [B-1:0] stepped = (tap_step[2] ? tap_carry : tap_row) +
                            (jump_now ? jump : B'(0));
    // Three vectors cover 2x8 RGB pixels. The neighboring block
    // supplies its own left pixel for the fourth window's right edge.
    logic [3:0] column;
    always_ff @(posedge clk) begin
        if (state==SIZE) column<=0;
        else if (next_block) column<=column==11 ? 4'd0 : column+1'b1;
    end
    // The input limit is the first incomplete 16-byte row. Compare
    // the next block's last possible read before advancing dense_base.
    // Each RGB block has two groups and seven terms per group.
    logic [11:0] need;
    logic ahead;
    always_ff @(posedge clk) begin
        if (state==SIZE) need<={1'b0,base}+12'd39;
        else if (next_block) need<=need+12'd3;
        // Predict the next block one clock early. Even with stalls
        // there are fourteen accepted requests between boundaries.
        ahead<=input_limit>need+12'd3;
        if (state==SIZE) window_ready<=0;
        else if (next_block) window_ready<=ahead;
        else window_ready<=input_limit>need;
    end
    wire [B-1:0] dense_delta = shared_row ?
        (term[4] ? B'(36) : B'(term[3])) : B'(term[8:2]);
    wire [B-1:0] dense_row = dense_base + dense_delta;
    wire [B-1:0] middle = dense_base + (term[4] ? B'(38) : B'(2));
    wire [B-1:0] right = dense_base + (term[4] ? B'(39) : term[3] ? B'(4) : B'(3));
    // Width five needs four shared left/right halos. Wider strips
    // retain the previous block's rightmost center. Only fetch the
    // first column of the next block for the top, middle and bottom.
    // A whole row occupies 24 words at width 48 and 48 words at
    // widths 24 and 12. The second 48-wide strip has no top padding.
    logic [B-1:0] halo_step [0:3];
    always_ff @(posedge clk) if (state == SIZE) begin
        halo_step[0] <= -(pitch << 1);
        halo_step[1] <= -pitch;
        halo_step[2] <= pitch;
        halo_step[3] <= pitch << 1;
        if (cache_left) begin
            halo_step[1] <= !pt[0] ? B'(2) : groups==2 ? -B'(22) :
                            groups==8 ? -B'(40) : -B'(32);
            halo_step[2] <= !pt[0] ? B'(26) : pitch;
            halo_step[3] <= !pt[0] ? B'(50) : groups==2 ? B'(26) :
                            groups==8 ? B'(56) : B'(64);
        end
    end
    always_comb begin
        in_a_addr = 0;
        in_mask = 0;
        in_sides = 0;
        for (integer i=0;i<4;i=i+1) begin
            logic [2:0] bank_sum;
            logic [B-1:0] row;
            bank_sum = {1'b0,origin[i][1:0]}+{1'b0,tap_bank};
            row = origin[i][A_BITS-1:2]+(bank_sum[2] ? tap_carry : tap_row);
            if (pixels > 11'(i) && (!pool || i==0) &&
                    (!dw || (valid_x[i][tx] && valid_y[i][ty]))) begin
                in_mask[i] = 1;
                in_a_addr[i*A_BITS+:A_BITS] = dw ? {row,bank_sum[1:0]} :
                    pool ? {tap_row,tap_bank} : {dense_row,2'(i)};
            end
            if (pool) begin
                in_mask[i]=(term+9'(i))<k;
                in_a_addr[i*A_BITS+:A_BITS]={tap_row,2'(i)};
            end
            if (reuse) begin
                // The two-beat path reads centers then outer pixels.
                // The narrow path has already saved both outer pixels.
                bank_sum={1'b0,origin[i][1:0]}+{1'b0,tap_bank}+
                         (stride_pair ? (fill_edge ? 3'd0 : right_taps ? 3'd2 : 3'd1) :
                          (narrow || !term[0]) ? 3'd1 : i==3 ? 3'd2 : 3'd0);
                row=origin[i][A_BITS-1:2]+(bank_sum[2] ? tap_carry : tap_row);
                in_a_addr[i*A_BITS+:A_BITS]={row,bank_sum[1:0]};
                in_mask[i]=pixels>11'(i) && valid_y[i][ty] &&
                  (stride_pair ? (!right_taps || valid_x[i][2]) :
                   !narrow && term[0] ? (i==0 && valid_x[i][0]) || (i==3 && valid_x[i][2]) : valid_x[i][1]);
            end
            in_sides[i] = pixels>11'(i) && valid_y[i][ty] && valid_x[i][0];
            in_sides[i+4] = pixels>11'(i) && valid_y[i][ty] && valid_x[i][2];
            if (narrow && !stride_pair && in_first) begin
                // Never read an unused halo from outside the source tile.
                row = dense_base + halo_step[i];
                in_a_addr[i*A_BITS+:A_BITS] = {row + B'(group_index), cache_left ? 2'd0 : 2'(i+2)};
                in_mask[i] = (!cache_left && i < 3 && valid_y[0][i%3] && valid_x[0][0]) ||
                             (i > 0 && pixels>3 && valid_y[3][(i+2)%3] && valid_x[3][2]);
            end
        end
        // Dense reads do not use depthwise side masks. Mark the second
        // beat of each RGB row and the read-free final beat instead.
        if (!dw) begin
            in_sides = {6'd0, shared_row && in_last, shared_row && term[2]};
            if (shared_row) begin
                if (in_last) in_mask = 0;
                else if (term[2]) begin
                    // The two middle words use the opposite bank pair to
                    // the right-hand RGB word. A missing right pixel pads.
                    in_mask={3'b011,column!=11};
                    in_a_addr[0+:A_BITS]={right,term[3],1'b0};
                    in_a_addr[A_BITS+:A_BITS]={middle,!term[3],1'b0};
                    in_a_addr[2*A_BITS+:A_BITS]={middle,!term[3],1'b1};
                end else begin
                    for (integer i=0;i<4;i=i+1)
                        in_a_addr[A_BITS*i+1]=term[3] ^ (i>=2);
                end
            end
        end
    end
    logic [W_BITS-1:0] w_base;
    // A center and one of its neighbors always share a pair of banks.
    assign in_w_addr = narrow || !reuse ? w_base : !term[0] ? w_base+1'b1 :
                       w_base[0] ? w_base : w_base+W_BITS'(2);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= IDLE;
        else if (flush) state <= IDLE;
        else case (state)
            IDLE: if (start) state <= SIZE;
            SIZE: state <= dw ? FILL : ISSUE;
            FILL: if (promote) state <= ISSUE;
            ISSUE: if (next_block) begin
                if (pixels <= 4) state <= IDLE;
                else if (dw && !promote) state <= FILL;
            end
            default: state <= IDLE;
        endcase
    end
    always_ff @(posedge clk) begin
        if (state == SIZE) jump <= B'(geometry[25:20]);
        if (state == SIZE) pixels <= geometry[10:0];
        if (state == SIZE) begin
            dense_base <= base;
            tap_row <= base;
            tap_bank <= 0;
            tx <= 0;
            ty <= 0;
            group_index <= 0;
            term <= 0;
            w_base <= 0;
        end else if (accept) begin
            if (in_last) begin
                term <= 0;
                tx <= 0;
                ty <= 0;
                tap_bank <= 0;
                if (final_group) begin
                    group_index <= 0;
                    w_base <= 0;
                    pixels <= pixels-11'd4;
                    dense_base <= dense_base+pitch;
                    tap_row <= base;
                end else begin
                    group_index <= group_index+1'b1;
                    tap_row <= base+B'(group_index)+1'b1;
                    w_base <= w_base + ((reuse || wide) ? W_BITS'(4) : w_base[0] ? W_BITS'(1) : W_BITS'(2));
                end
            end else begin
                term <= next_term;
                w_base <= w_base + (narrow ? (jump_now ? W_BITS'(4) : W_BITS'(0)) : reuse ? (term[0] ? W_BITS'(3) : W_BITS'(0)) : W_BITS'(delta));
                tap_row <= pool ? tap_carry : stepped;
                tap_bank <= tap_step[1:0];
                if (jump_now) begin tx<=0; ty<=ty+1'b1; end
                else tx<=tx+1'b1;
            end
        end
    end
endmodule
