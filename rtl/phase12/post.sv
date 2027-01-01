// Bias and requantize one raw sum per clock. The corrected bias already
// accounts for the input zero point. Activation lookup follows this unit.
// The multiplier is nonnegative and shift is in [0,63]. The 33-bit add
// retains the full signed range, including (-2^31) + (-2^31).
module phase7_post (
    input  logic clk, rst_n, flush,
    input  logic in_valid,
    output logic in_ready,
    input  logic signed [31:0] in_sum, in_bias, in_multiplier,
    input  logic [5:0] in_shift,
    input  logic signed [7:0] in_zp,
    output logic out_valid,
    input  logic out_ready,
    output logic signed [7:0] out_value
);
    // A single clock enable holds all data and tags on an output stall.
    logic [6:0] valid;
    assign out_valid = rst_n && !flush && valid[6];
    assign in_ready = rst_n && !flush && (!valid[6] || out_ready);
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) valid <= 0;
        else if (flush) valid <= 0;
        else if (in_ready) valid <= {valid[5:0],in_valid};
    end

    logic signed [32:0] corrected;
    logic [32:0] magnitude;
    logic [30:0] multiplier1, multiplier2;
    logic [63:0] product;
    logic [5:0] shift1, shift2, shift3;
    logic [2:0] shift4;
    // After a byte shift the remaining shift is at most seven bits.
    // Bits 16 and above can only indicate saturation. Summarize them
    // per byte before the barrel shifter, in parallel with the low path.
    wire [64:0] guarded = {product, 1'b0};
    wire [6:0] nonzero;
    for (genvar b=0;b<6;b=b+1)
        assign nonzero[b]=|guarded[16+8*b+:8];
    assign nonzero[6]=guarded[64];
    logic [15:0] coarse, fine;
    logic coarse_overflow, fine_overflow;
    logic [4:0] negative;
    logic signed [7:0] zp [0:5];
    logic [8:0] rounded;
    wire signed [9:0] absolute_value = $signed({1'b0,rounded});
    wire signed [9:0] with_offset = $signed({{2{zp[5][7]}},zp[5]}) +
                                    (negative[4] ? -absolute_value : absolute_value);

    always_ff @(posedge clk) if (in_ready) begin
        zp[0] <= in_zp;
        for (integer i=1; i<6; i=i+1) zp[i] <= zp[i-1];

        corrected <= {in_sum[31],in_sum} + {in_bias[31],in_bias};
        multiplier1 <= in_multiplier[30:0];
        shift1 <= in_shift;

        negative <= {negative[3:0],corrected[32]};
        magnitude <= corrected[32] ? -$unsigned(corrected) : $unsigned(corrected);
        multiplier2 <= multiplier1;
        shift2 <= shift1;

        product <= magnitude * multiplier2;
        shift3 <= shift2;

        // Keep a guard bit below the integer for round-to-nearest,
        // ties away from zero. For shift=0 this bit stays zero.
        coarse <= 16'(guarded >> {shift3[5:3],3'b0});
        coarse_overflow <= |(nonzero & (7'h7f << shift3[5:3]));
        shift4 <= shift3[2:0];
        fine <= coarse >> shift4;
        fine_overflow <= coarse_overflow;

        // Any magnitude >= 256 saturates even after an opposite-sign
        // INT8 zero point. Cap here to keep the final signed adder small.
        rounded <= (fine_overflow || |fine[15:9]) ? 9'd256 : {1'b0,fine[8:1]} + {8'b0,fine[0]};
        if (with_offset > 10'sd127) out_value <= 8'sd127;
        else if (with_offset < -10'sd128) out_value <= 8'sh80;
        else out_value <= with_offset[7:0];
    end

    // synthesis translate_off
    always @(posedge clk) if (in_valid && in_ready && in_multiplier[31])
        $fatal(1, "Negative output scale");
    // synthesis translate_on
endmodule
