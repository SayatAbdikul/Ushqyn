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
    typedef enum logic [2:0] {IDLE, SIZE, ORIGIN, ROW_STEP, FILL, ISSUE} state_t;
    state_t state;
    wire dw = cfg[7:0] == 1;
    wire pool = cfg[7:0] == 2;
    wire stride2 = cfg[15:8] == 2;
    wire [7:0] pt = cfg[23:16], pl = cfg[31:24];
    wire [7:0] groups = cfg[39:32], oc_groups = cfg[47:40];
    wire [7:0] ih = cfg[55:48], iw = cfg[63:56];
    wire [7:0] oh = cfg[71:64], ow = cfg[79:72];
    wire reuse = dw && !stride2 && iw==ow && iw>=4 && cfg[88:80]==9;
    // With five columns the right halo word of one row is also
    // the left halo of the next row. Fetch all four halos together.
    wire narrow = cfg[127] && dw;
    wire shared_row = cfg[127] && !dw;
    wire [8:0] k = narrow ? 9'd4 : reuse ? 9'd6 : cfg[88:80];
    wire [B-1:0] base = cfg[104+:B];
    wire [B-1:0] pitch = B'(groups);
    wire [A_BITS-1:0] pad_top = {{(A_BITS-8){pt[7]}},pt};
    wire [A_BITS-1:0] pad_left = {{(A_BITS-8){pl[7]}},pl};
    logic [15:0] pixels;
    logic [8:0] term;
    // Weights are padded to even K. Only rows padded to a multiple
    // of four may advance by four without crossing an OC4 boundary.
    wire wide = !in_depthwise && k[1]==k[0];
    wire [8:0] delta = pool ? 9'd4 : in_depthwise ? 9'd1 : wide ? 9'd4 : 9'd2;
    wire [8:0] next_term = term + delta;
    wire final_group = {2'b0,group_index}+8'd1 == oc_groups;
    assign busy = state != IDLE && rst_n && !flush;
    assign in_valid = state == ISSUE;
    assign in_depthwise = dw || pool;
    assign in_first = term == 0;
    assign in_last = next_term >= k;
    assign in_offset = narrow ? term[1:0] : reuse ? {1'b1,term[0]} : pool ? 2'd1 : in_depthwise ? 2'b00 : term[1:0];
    assign in_pad = cfg[103:96];

    // One shared multiply for size, signed origin, row increment, then
    // prefetching the four spatial origins during the previous 3x3 block.
    // Low bits of the product suffice for modular bank-address arithmetic.
    logic [A_BITS-1:0] pos;
    logic [A_BITS-1:0] factor;
    logic [7:0] scale;
    // Register the geometry differences before the address multiply.
    // Both values are invariant from ROW_STEP to the last tap.
    logic [A_BITS-1:0] row_delta, line_jump;
    always_ff @(posedge clk) if (state == SIZE) begin
        row_delta <= A_BITS'(iw) - (reuse ? A_BITS'(0) : A_BITS'(2));
        line_jump <= (A_BITS'(iw)-A_BITS'(ow)+1'b1) << stride2;
    end
    always_comb begin
        factor = pos >> 2;
        scale = groups;
        case (state)
            SIZE: begin factor = A_BITS'(oh); scale = ow; end
            ORIGIN: begin factor = pad_top; scale = iw; end
            ROW_STEP: factor = row_delta >> 2;
            default: ;
        endcase
    end
    // Free the half DSP for output lanes. Only the low 16 bits are used.
    wire [15:0] parts [0:7];
    for (genvar n=0; n<8; n=n+1) begin : shift_add
        assign parts[n] = scale[n] ? (16'(factor) << n) : 16'd0;
    end
    // Register the partial products. The setup states consume the
    // preceding state's result. During a scan, delay the bank and slot
    // by the same cycle as the address product.
    logic [15:0] pairs [0:3];
    for (genvar m=0; m<4; m=m+1) begin : pair_sum
        always_ff @(posedge clk) pairs[m] <= parts[2*m] + parts[2*m+1];
    end
    wire [15:0] product = (pairs[0]+pairs[1]) + (pairs[2]+pairs[3]);
    wire [A_BITS-1:0] top_offset = product[A_BITS-1:0];
    logic [1:0] queued_slot, queued_bank;
    logic save_pos;

    logic [7:0] ox;
    logic [9:0] x, y;
    logic [2:0] filled;
    logic [A_BITS-1:0] queued_pos [0:3], origin [0:3];
    logic [2:0] queued_x [0:3], queued_y [0:3], valid_x [0:3], valid_y [0:3];
    wire advance_pixel = (state == FILL || state == ISSUE) && dw && filled < 4;
    wire accept = in_valid && in_ready;
    wire next_block = accept && in_last && final_group;
    wire promote = (state == FILL || (next_block && dw)) && filled == 5;
    // Unsigned values at the top of the ten-bit range denote negative
    // coordinates. Addition wraps through zero when a tap enters the image.
    always_ff @(posedge clk) begin
        if (state == ROW_STEP) begin
            ox <= 0;
            pos <= -top_offset-pad_left;
            x <= -pad_left[9:0];
            y <= -pad_top[9:0];
        end
        save_pos <= advance_pixel;
        queued_slot <= filled[1:0];
        queued_bank <= pos[1:0];
        if (save_pos) queued_pos[queued_slot] <= {product[B-1:0],queued_bank};
        if (state == ORIGIN || promote) filled <= 0;
        else if (advance_pixel || filled == 4) filled <= filled+1'b1;
        if (advance_pixel) begin
            for (integer j=0;j<3;j=j+1) begin
                queued_x[filled[1:0]][j] <= (x+10'(j)) < {2'b0,iw};
                queued_y[filled[1:0]][j] <= (y+10'(j)) < {2'b0,ih};
            end
            if (ox+1'b1 == ow) begin
                pos <= pos+line_jump;
                ox <= 0;
                x <= -pad_left[9:0];
                y <= y+(stride2 ? 10'd2 : 10'd1);
            end else begin
                pos <= pos+(stride2 ? A_BITS'(2) : A_BITS'(1));
                ox <= ox+1'b1;
                x <= x+(stride2 ? 10'd2 : 10'd1);
            end
        end
        if (promote) begin
            for (integer i=0;i<4;i=i+1) begin
                origin[i] <= queued_pos[i];
                valid_x[i] <= queued_x[i];
                valid_y[i] <= queued_y[i];
            end
        end
    end

    // Advance one tap along the row or jump iw-2 positions after tap 2.
    // A carry out of the spatial bank adds one complete channel pitch.
    logic [1:0] tx, ty, tap_bank;
    logic [B-1:0] tap_row, jump, dense_base;
    wire jump_now = narrow ? term != 0 : dw && (reuse ? term[0] : tx==2);
    wire [2:0] tap_step = {1'b0,tap_bank}+
                          (jump_now ? {1'b0,row_delta[1:0]} : reuse ? 3'd0 : 3'd1);
    wire [B-1:0] tap_carry = tap_row + pitch;
    wire [B-1:0] stepped = (tap_step[2] ? tap_carry : tap_row) +
                            (jump_now ? jump : B'(0));
    // A compact 48-column stem stores five words per four pixels.
    // Its last two words start one row (12*5 words) after the first.
    wire [B-1:0] dense_delta = shared_row && term>=20 ?
                               B'(60) + B'(term[3]) : B'(term[8:2]);
    wire [B-1:0] dense_row = dense_base + dense_delta;
    always_comb begin
        in_a_addr = 0;
        in_mask = 0;
        in_sides = 0;
        for (integer i=0;i<4;i=i+1) begin
            logic [2:0] bank_sum;
            logic [B-1:0] row;
            bank_sum = {1'b0,origin[i][1:0]}+{1'b0,tap_bank};
            row = origin[i][A_BITS-1:2]+(bank_sum[2] ? tap_carry : tap_row);
            if (pixels > 16'(i) && (!pool || i==0) &&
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
                         ((narrow || !term[0]) ? 3'd1 : i==3 ? 3'd2 : 3'd0);
                row=origin[i][A_BITS-1:2]+(bank_sum[2] ? tap_carry : tap_row);
                in_a_addr[i*A_BITS+:A_BITS]={row,bank_sum[1:0]};
                in_mask[i]=pixels>16'(i) && valid_y[i][ty] &&
                  (!narrow && term[0] ? (i==0 && valid_x[i][0]) || (i==3 && valid_x[i][2]) : valid_x[i][1]);
            end
            in_sides[i] = pixels>16'(i) && valid_y[i][ty] && valid_x[i][0];
            in_sides[i+4] = pixels>16'(i) && valid_y[i][ty] && valid_x[i][2];
            if (narrow && in_first) begin
                // Relative pixel offsets -6, -1, +4, +9 hit banks 2,3,0,1.
                // Never read an unused halo from outside the source tile.
                case (i)
                    0: row = dense_base - (pitch << 1);
                    1: row = dense_base - pitch;
                    2: row = dense_base + pitch;
                    default: row = dense_base + (pitch << 1);
                endcase
                in_a_addr[i*A_BITS+:A_BITS] = {row + B'(group_index), 2'(i+2)};
                in_mask[i] = (i < 3 && valid_y[0][i%3] && valid_x[0][0]) ||
                             (i > 0 && pixels>3 && valid_y[3][(i+2)%3] && valid_x[3][2]);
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
            SIZE: state <= ORIGIN;
            ORIGIN: state <= dw ? ROW_STEP : ISSUE;
            ROW_STEP: state <= FILL;
            FILL: if (promote) state <= ISSUE;
            ISSUE: if (next_block) begin
                if (pixels <= 4) state <= IDLE;
                else if (dw && !promote) state <= FILL;
            end
            default: state <= IDLE;
        endcase
    end
    always_ff @(posedge clk) begin
        if (state == FILL && filled == 0) jump <= product[B-1:0];
        if (state == ORIGIN) pixels <= product;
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
                    pixels <= pixels-16'd4;
                    dense_base <= dense_base+pitch;
                    tap_row <= base;
                end else begin
                    group_index <= group_index+1'b1;
                    tap_row <= base+B'(group_index)+1'b1;
                    w_base <= w_base + ((reuse || wide) ? W_BITS'(4) : w_base[0] ? W_BITS'(1) : W_BITS'(2));
                end
            end else begin
                term <= next_term;
                w_base <= w_base + (narrow ? (in_first ? W_BITS'(0) : W_BITS'(4)) : reuse ? (term[0] ? W_BITS'(3) : W_BITS'(0)) : W_BITS'(delta));
                tap_row <= pool ? tap_carry : stepped;
                tap_bank <= tap_step[1:0];
                if (jump_now) begin tx<=0; ty<=ty+1'b1; end
                else tx<=tx+1'b1;
            end
        end
    end
endmodule
