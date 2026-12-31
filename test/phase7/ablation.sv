// Test-only issue barrier. The tile itself is identical for A and B.
// The existing C++ driver sees a stalled request while a block drains.
module phase7_ablation #(
    parameter integer K_LANES = 1,
    parameter integer ACC_BITS = 21,
    parameter bit SERIAL = 0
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
    output logic signed [7:0] out_value
);
    logic waiting;
    wire tile_ready;
    wire allow_issue = !SERIAL || !waiting;
    wire retire = out_valid && out_ready && out_index == 15;
    assign in_ready = tile_ready && allow_issue;

    phase7_tile #(.K_LANES(K_LANES), .ACC_BITS(ACC_BITS)) tile (
        .in_valid(in_valid && allow_issue), .in_ready(tile_ready), .*
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n || flush) waiting <= 0;
        else if (in_valid && in_ready && in_last) waiting <= 1;
        else if (retire) waiting <= 0;
    end
    if (SERIAL) begin : serial_checks
        assert property (@(posedge clk) disable iff (!rst_n || flush)
            waiting |-> !tile.in_valid && !in_ready);
        assert property (@(posedge clk) disable iff (!rst_n || flush)
            out_valid |-> waiting);
    end
endmodule
