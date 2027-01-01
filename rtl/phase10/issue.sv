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
    output logic [7:0] in_pad,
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
    wire [8:0] k = cfg[88:80];
    wire [B-1:0] base = cfg[104+:B];
    wire [B-1:0] pitch = B'(groups);
    wire [A_BITS-1:0] pad_top = {{(A_BITS-8){pt[7]}},pt};
    wire [A_BITS-1:0] pad_left = {{(A_BITS-8){pl[7]}},pl};
    logic [15:0] pixels;
    logic [8:0] term;
    // Weights are padded to even K. Only rows padded to a multiple
    // of four may advance by four without crossing an OC4 boundary.
    wire wide = !in_depthwise && k[1]==k[0];
    wire [8:0] delta = in_depthwise ? 9'd1 : wide ? 9'd4 : 9'd2;
    wire [8:0] next_term = term + delta;
    wire final_group = {2'b0,group_index}+8'd1 == oc_groups;
    assign busy = state != IDLE && rst_n && !flush;
    assign in_valid = state == ISSUE && busy;
    assign in_depthwise = dw || pool;
    assign in_first = term == 0;
    assign in_last = next_term >= k;
    assign in_offset = in_depthwise ? 2'b00 : term[1:0];
    assign in_pad = cfg[103:96];

    // One shared multiply for size, signed origin, row increment, then
    // prefetching the four spatial origins during the previous 3x3 block.
    // Low bits of the product suffice for modular bank-address arithmetic.
    logic [A_BITS-1:0] pos;
    logic [A_BITS-1:0] factor;
    logic [7:0] scale;
    wire [A_BITS-1:0] row_delta = A_BITS'(iw)-2;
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
    wire [15:0] product = factor * scale;

    // Separate the multiply and origin subtraction across setup states.
    logic [A_BITS-1:0] top_offset;
    always_ff @(posedge clk) if (state == ORIGIN) top_offset <= product[A_BITS-1:0];

    logic [7:0] ox;
    logic [9:0] x, y;
    logic [2:0] filled;
    logic [A_BITS-1:0] queued_pos [0:3], origin [0:3];
    logic [2:0] queued_x [0:3], queued_y [0:3], valid_x [0:3], valid_y [0:3];
    wire [A_BITS-1:0] line_jump = (A_BITS'(iw)-A_BITS'(ow)+1'b1) << stride2;
    wire advance_pixel = (state == FILL || state == ISSUE) && dw && filled < 4;
    wire accept = in_valid && in_ready;
    wire next_block = accept && in_last && final_group;
    wire promote = (state == FILL && filled == 4) || (next_block && dw);
    // Unsigned values at the top of the ten-bit range denote negative
    // coordinates. Addition wraps through zero when a tap enters the image.
    always_ff @(posedge clk) begin
        if (state == ROW_STEP) begin
            ox <= 0;
            pos <= -top_offset-pad_left;
            x <= -pad_left[9:0];
            y <= -pad_top[9:0];
        end
        if (state == ORIGIN || promote) filled <= 0;
        else if (advance_pixel) begin
            filled <= filled+1'b1;
            queued_pos[filled[1:0]] <= {product[B-1:0],pos[1:0]};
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
    wire [2:0] tap_step = {1'b0,tap_bank}+
                          (dw && tx == 2 ? {1'b0,row_delta[1:0]} : 3'd1);
    wire [B-1:0] tap_carry = tap_row + pitch;
    wire [B-1:0] stepped = (tap_step[2] ? tap_carry : tap_row) +
                            (dw && tx == 2 ? jump : B'(0));
    wire [B-1:0] dense_row = dense_base+B'(term[8:2]);
    always_comb begin
        in_a_addr = 0;
        in_mask = 0;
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
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) state <= IDLE;
        else if (flush) state <= IDLE;
        else case (state)
            IDLE: if (start) state <= SIZE;
            SIZE: state <= dw ? ORIGIN : ISSUE;
            ORIGIN: state <= ROW_STEP;
            ROW_STEP: state <= FILL;
            FILL: if (filled == 4) state <= ISSUE;
            ISSUE: if (next_block && pixels <= 4) state <= IDLE;
            default: state <= IDLE;
        endcase
    end
    always_ff @(posedge clk) begin
        if (state == ROW_STEP) jump <= product[B-1:0];
        if (state == SIZE) begin
            pixels <= product;
            dense_base <= base;
            tap_row <= base;
            tap_bank <= 0;
            tx <= 0;
            ty <= 0;
            group_index <= 0;
            term <= 0;
            in_w_addr <= 0;
        end else if (accept) begin
            if (in_last) begin
                term <= 0;
                tx <= 0;
                ty <= 0;
                tap_bank <= 0;
                if (final_group) begin
                    group_index <= 0;
                    in_w_addr <= 0;
                    pixels <= pixels-4;
                    dense_base <= dense_base+pitch;
                    tap_row <= base;
                end else begin
                    group_index <= group_index+1'b1;
                    tap_row <= base+B'(group_index)+1'b1;
                    in_w_addr <= in_w_addr + (wide ? W_BITS'(4) : in_w_addr[0] ? W_BITS'(1) : W_BITS'(2));
                end
            end else begin
                term <= next_term;
                in_w_addr <= in_w_addr+W_BITS'(delta);
                tap_row <= stepped;
                tap_bank <= tap_step[1:0];
                if (tx==2) begin tx<=0; ty<=ty+1'b1; end
                else tx<=tx+1'b1;
            end
        end
    end
endmodule
