// Each of the 64 products has its own running sum. In dense mode
// the last stage reduces four partial sums per result. In sparse mode
// the four partials are independent channels for a pair of pixels.
// Drain one OC4 word per clock. Four dense words or sixteen sparse
// words can drain while the next block accumulates.
module phase7_array #(
    parameter integer ACC_BITS = 32,
    parameter bit OVERLAP = 1
) (
    input  logic clk, rst_n, flush,
    input  logic in_valid,
    output logic in_ready,
    input  logic in_first, in_last, in_depthwise,
    input  logic [127:0] in_x, in_w, in_high,
    input logic two_pixels,
    input logic [17:0] pair_x,
    input  logic [127:0] in_dw, in_other, in_third,
    input logic [1:0] variant,
    output logic out_valid,
    input  logic out_ready,
    output logic [3:0] out_index,
    output logic signed [31:0] out_sum, out_sum_odd, out_sum2, out_sum3,
    output logic busy
);
    logic product_valid, product_last;
    logic [1:0] sub;
    logic partial, draining, serial_wait;
    logic signed [ACC_BITS-1:0] snapshot [0:63];

    wire enabled = rst_n && !flush;
    logic [3:0] out_index_q, delayed_index;
    wire pop = draining && out_ready;
    wire shift_row = pop && (!two_pixels || sub==3);
    wire finish = shift_row && out_index_q==12;
    wire step = !(product_valid && product_last && draining && !finish);
    wire push = in_valid && in_ready;
    wire capture = step && product_valid && product_last;
    logic delayed, valid;
    assign in_ready = step && (OVERLAP || !serial_wait || finish);
    assign busy = enabled && (partial || product_valid || draining || delayed || valid);
    assign out_valid = enabled && valid;

    // All four partial sums fit in ACC_BITS after reduction. Taking
    // the sum modulo 2^ACC_BITS also covers cancellation across lanes.
    wire signed [31:0] result [0:3];
    for (genvar c=0;c<4;c=c+1) begin : outputs
        logic signed [ACC_BITS-1:0] left, right, selected, value;
        always_ff @(posedge clk) if (out_ready) begin
            left <= snapshot[4*c]+snapshot[4*c+1];
            right <= snapshot[4*c+2]+snapshot[4*c+3];
            selected <= snapshot[4*c+int'(sub)];
            value <= two_pixels ? selected : left+right;
        end
        assign result[c] = {{(32-ACC_BITS){value[ACC_BITS-1]}},value};
    end
    assign out_sum=result[0];
    assign out_sum_odd=result[1];
    assign out_sum2=result[2];
    assign out_sum3=result[3];
    always_ff @(posedge clk) if (out_ready) begin
        delayed_index <= out_index_q;
        out_index <= delayed_index;
    end
    // Clear occupancy on abort. Each accumulator separately clears its feedback.
    task automatic clear_control;
        begin
            product_valid <= 0;
            sub <= 0; delayed <= 0; valid <= 0;
            partial <= 0;
            serial_wait <= 0;
            draining <= 0;
            out_index_q <= 0;
        end
    endtask
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) clear_control();
        else if (flush) clear_control();
        else begin
            if (step) begin
                product_valid <= push;
            end
            if (out_ready) begin
                valid <= delayed;
                delayed <= draining;
            end
            if (push) partial <= !in_last;
            if (push && in_last) serial_wait <= 1;
            else if (finish) serial_wait <= 0;
            if (capture) begin
                draining <= 1;
                out_index_q <= 0;
                sub <= 0;
            end else if (pop) begin
                sub <= sub+1'b1;
                draining <= !finish;
                if (shift_row) out_index_q <= out_index_q + 4'd4;
            end
        end
    end

    always_ff @(posedge clk) if (step) begin
        product_last <= in_last;
    end

    for (genvar i = 0; i < 16; i = i+1) begin : cells
        localparam integer R = i/4, C = i%4;

        wire signed [7:0] x0 = in_depthwise ? in_dw[i*8+:8] : in_x[0+R*8+:8], w0 = in_w[0+C*8+:8];
        wire signed [8:0] ax0 = two_pixels ? pair_x[0+:9] : {x0[7],x0};
        wire signed [7:0] bw0 = two_pixels ? in_w[R*32+C*8+:8] : w0;
        wire [17:0] p0;
        MULT9X9 #(.OUT_REG(1'b1)) mul0 (
            .A(ax0), .B({bw0[7],bw0}), .ASIGN(1'b1), .BSIGN(1'b1),
            .SIA(9'd0), .SIB(9'd0), .ASEL(1'b0), .BSEL(1'b0), .SOA(), .SOB(),
            .CLK(clk), .CE(step), .RESET(1'b0), .DOUT(p0));

        wire pool = in_depthwise && variant==1 && R==0;
        wire paired = in_depthwise && variant[1];
        wire triple = in_depthwise && variant==2;
        wire signed [7:0] x1 = pool ? in_dw[32+C*8+:8] : paired ? in_other[i*8+:8] : in_x[32+R*8+:8], w1 = pool ? in_w[C*8+:8] : paired ? in_w[32+C*8+:8] : in_depthwise ? 8'sd0 : in_w[32+C*8+:8];
        wire signed [8:0] ax1 = two_pixels ? pair_x[9+:9] : {x1[7],x1};
        wire signed [7:0] bw1 = two_pixels ? in_w[R*32+C*8+:8] : w1;
        wire [17:0] p1;
        MULT9X9 #(.OUT_REG(1'b1)) mul1 (
            .A(ax1), .B({bw1[7],bw1}), .ASIGN(1'b1), .BSIGN(1'b1),
            .SIA(9'd0), .SIB(9'd0), .ASEL(1'b0), .BSEL(1'b0), .SOA(), .SOB(),
            .CLK(clk), .CE(step), .RESET(1'b0), .DOUT(p1));

        wire signed [7:0] x2 = pool ? in_dw[64+C*8+:8] : triple ? in_third[i*8+:8] : in_x[64+R*8+:8], w2 = pool ? in_w[C*8+:8] : in_depthwise && !triple ? 8'sd0 : in_w[64+C*8+:8];
        wire signed [8:0] ax2 = two_pixels ? pair_x[0+:9] : {x2[7],x2};
        wire signed [7:0] bw2 = two_pixels ? in_high[R*32+C*8+:8] : w2;
        wire [17:0] p2;
        MULT9X9 #(.OUT_REG(1'b1)) mul2 (
            .A(ax2), .B({bw2[7],bw2}), .ASIGN(1'b1), .BSIGN(1'b1),
            .SIA(9'd0), .SIB(9'd0), .ASEL(1'b0), .BSEL(1'b0), .SOA(), .SOB(),
            .CLK(clk), .CE(step), .RESET(1'b0), .DOUT(p2));

        wire signed [7:0] x3 = pool ? in_dw[96+C*8+:8] : in_x[96+R*8+:8], w3 = pool ? in_w[C*8+:8] : in_depthwise ? 8'sd0 : in_w[96+C*8+:8];
        wire signed [8:0] ax3 = two_pixels ? pair_x[9+:9] : {x3[7],x3};
        wire signed [7:0] bw3 = two_pixels ? in_high[R*32+C*8+:8] : w3;
        wire [17:0] p3;
        MULT9X9 #(.OUT_REG(1'b1)) mul3 (
            .A(ax3), .B({bw3[7],bw3}), .ASIGN(1'b1), .BSIGN(1'b1),
            .SIA(9'd0), .SIB(9'd0), .ASEL(1'b0), .BSEL(1'b0), .SOA(), .SOB(),
            .CLK(clk), .CE(step), .RESET(1'b0), .DOUT(p3));

        wire signed [16:0] products [0:3];
        assign products[0]=p0[16:0];
        assign products[1]=p1[16:0];
        assign products[2]=p2[16:0];
        assign products[3]=p3[16:0];
        for (genvar j=0;j<4;j=j+1) begin : lanes
            localparam integer L = i*4+j;
            logic signed [ACC_BITS-1:0] acc;
            wire signed [ACC_BITS-1:0] term = {{(ACC_BITS-17){products[j][16]}},products[j]};
            wire signed [ACC_BITS-1:0] sum = acc + term;
            // Clear the feedback on the last beat, also on abort. There
            // is no first-beat mux ahead of the carry chain.
            always_ff @(posedge clk) begin
                if (!rst_n || flush || capture) acc<=0;
                else if (step && product_valid) acc<=sum;
            end
            if (L<48) begin : chain
                always_ff @(posedge clk) begin
                    if (capture) snapshot[L]<=sum;
                    else if (shift_row) snapshot[L]<=snapshot[L+16];
                end
            end else begin : tail
                always_ff @(posedge clk) if (capture) snapshot[L]<=sum;
            end
        end
    end

`ifndef SYNTHESIS
    initial begin
        if (ACC_BITS < 18 || ACC_BITS > 32) $fatal(1, "Expected ACC_BITS in [18,32]");
    end
    always @(posedge clk) if (push && (partial == in_first))
        $fatal(1, "Missing or repeated in_first");
`endif
endmodule
