// 4 pixels x 4 channels. On a valid/ready edge, k=0 uses the low
// 32-bit words of in_x and in_w. The next three words correspond to k=1..3.
// Each word has pixel (x) or channel (w) 0 in the least significant byte.
// Zero unused weight words for dense tails and two-product beats.
// Depthwise can use one, two or three taps. Pooling reduces four pixels.
//
// in_first replaces the sum. in_last snapshots all 16 sums, including
// this beat. Output order is pixel first, channels 0..3 within each pixel.
// Two-pixel mode maps eight output channels per pixel. Each low half
// of an in_x word holds two unsigned activations. Its in_w and in_high
// words hold channels 0..3 and 4..7. Other modes use signed INT8.
// Require every prefix to fit ACC_BITS. The caller must prove this bound.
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
    input  logic [127:0] in_dw, in_other, in_third,
    input logic [1:0] variant,
    output logic out_valid,
    input  logic out_ready,
    output logic [3:0] out_index,
    output logic signed [31:0] out_sum, out_sum_odd, out_sum2, out_sum3,
    output logic busy
);
    logic product_valid, product_first, product_last;
    logic term_valid, term_first, term_last;
    logic partial, draining, serial_wait;
    logic signed [ACC_BITS-1:0] snapshot [0:15];

    wire enabled = rst_n && !flush;
    assign out_valid = enabled && draining;
    wire pop = draining && out_ready;
    wire finish = pop && out_index == 4'd12;
    // A blocked snapshot only freezes the pipeline when another block
    // reaches its final addition. The old output can continue to drain.
    wire step = !(term_valid && term_last && draining && !finish);
    assign in_ready = step && (OVERLAP || !serial_wait || finish);
    wire push = in_valid && in_ready;
    wire capture = step && term_valid && term_last;
    assign busy = enabled && (partial || product_valid || term_valid || draining);
    assign out_sum = {{(32-ACC_BITS){snapshot[0][ACC_BITS-1]}},snapshot[0]};

    assign out_sum_odd = {{(32-ACC_BITS){snapshot[1][ACC_BITS-1]}},snapshot[1]};

    assign out_sum2 = {{(32-ACC_BITS){snapshot[2][ACC_BITS-1]}},snapshot[2]};
    assign out_sum3 = {{(32-ACC_BITS){snapshot[3][ACC_BITS-1]}},snapshot[3]};
    // Reset only occupancy and index. Neither the pipeline data nor the
    // accumulators are consumed after a flush until a new first beat arrives.
    task automatic clear_control;
        begin
            product_valid <= 0;
            term_valid <= 0;
            partial <= 0;
            serial_wait <= 0;
            draining <= 0;
            out_index <= 0;
        end
    endtask
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) clear_control();
        else if (flush) clear_control();
        else begin
            if (step) begin
                product_valid <= push;
                term_valid <= product_valid;
            end
            if (push) partial <= !in_last;
            if (push && in_last) serial_wait <= 1;
            else if (finish) serial_wait <= 0;
            if (capture) begin
                draining <= 1;
                out_index <= 0;
            end else if (pop) begin
                draining <= !finish;
                out_index <= out_index + 4'd4;
            end
        end
    end

    always_ff @(posedge clk) if (step) begin
        product_first <= in_first;
        product_last <= in_last;
        term_first <= product_first;
        term_last <= product_last;
    end

    for (genvar i = 0; i < 16; i = i+1) begin : cells
        localparam integer R = i/4, C = i%4;

        wire signed [7:0] x0 = in_depthwise ? in_dw[i*8+:8] : in_x[0+R*8+:8], w0 = in_w[0+C*8+:8];
        wire signed [8:0] ax0 = two_pixels ? {1'b0,in_x[0+(i/8)*8+:8]} : {x0[7],x0};
        wire signed [7:0] bw0 = two_pixels && (i%8)>=4 ? in_high[0+C*8+:8] : w0;
        logic signed [16:0] p0;
        always_ff @(posedge clk) if (step) p0 <= ax0*bw0;
        wire signed [17:0] a0 = {p0[16],p0};

        wire pool = in_depthwise && variant==1 && R==0;
        wire paired = in_depthwise && variant[1];
        wire triple = in_depthwise && variant==2;
        wire signed [7:0] x1 = pool ? in_dw[32+C*8+:8] : paired ? in_other[i*8+:8] : in_x[32+R*8+:8], w1 = pool ? in_w[C*8+:8] : paired ? in_w[32+C*8+:8] : in_depthwise ? 8'sd0 : in_w[32+C*8+:8];
        wire signed [8:0] ax1 = two_pixels ? {1'b0,in_x[32+(i/8)*8+:8]} : {x1[7],x1};
        wire signed [7:0] bw1 = two_pixels && (i%8)>=4 ? in_high[32+C*8+:8] : w1;
        logic signed [16:0] p1;
        always_ff @(posedge clk) if (step) p1 <= ax1*bw1;
        wire signed [17:0] a1 = {p1[16],p1};

        wire signed [7:0] x2 = pool ? in_dw[64+C*8+:8] : triple ? in_third[i*8+:8] : in_x[64+R*8+:8], w2 = pool ? in_w[C*8+:8] : in_depthwise && !triple ? 8'sd0 : in_w[64+C*8+:8];
        wire signed [8:0] ax2 = two_pixels ? {1'b0,in_x[64+(i/8)*8+:8]} : {x2[7],x2};
        wire signed [7:0] bw2 = two_pixels && (i%8)>=4 ? in_high[64+C*8+:8] : w2;
        logic signed [16:0] p2;
        always_ff @(posedge clk) if (step) p2 <= ax2*bw2;
        wire signed [17:0] a2 = {p2[16],p2};

        wire signed [7:0] x3 = pool ? in_dw[96+C*8+:8] : in_x[96+R*8+:8], w3 = pool ? in_w[C*8+:8] : in_depthwise ? 8'sd0 : in_w[96+C*8+:8];
        wire signed [8:0] ax3 = two_pixels ? {1'b0,in_x[96+(i/8)*8+:8]} : {x3[7],x3};
        wire signed [7:0] bw3 = two_pixels && (i%8)>=4 ? in_high[96+C*8+:8] : w3;
        logic signed [16:0] p3;
        always_ff @(posedge clk) if (step) p3 <= ax3*bw3;
        wire signed [17:0] a3 = {p3[16],p3};

        // Two carry-save stages keep the individual products in small DSPs.
        // The sparse mode also fits, including 4 * 255 * (-128).
        wire [17:0] s0 = a0 ^ a1 ^ a2;
        wire [17:0] c0 = ((a0 & a1) | (a1 & a2) | (a0 & a2)) << 1;
        wire [17:0] s1 = s0 ^ c0 ^ a3;
        wire [17:0] c1 = ((s0 & c0) | (s0 & a3) | (c0 & a3)) << 1;
        logic signed [17:0] term;
        logic signed [ACC_BITS-1:0] acc;
        always_ff @(posedge clk) if (step) term <= s1 + c1;
        wire [ACC_BITS-1:0] addend = {{(ACC_BITS-18){term[17]}},term};
        wire [ACC_BITS-1:0] sum = (term_first ? {ACC_BITS{1'b0}} : acc) + addend;
        always_ff @(posedge clk) if (step && term_valid) acc <= sum;
        // Retire one spatial position with all four output channels.
        if (i < 12) begin : shift
            always_ff @(posedge clk) begin
                if (capture) snapshot[i] <= sum;
                else if (pop) snapshot[i] <= snapshot[i+4];
            end
        end else begin : end_of_chain
            always_ff @(posedge clk) if (capture) snapshot[i] <= sum;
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
