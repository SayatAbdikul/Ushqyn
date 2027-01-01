// Phase 14 command RAM. The sequencer reads a 64-bit word in one cycle.
// The UART writes one byte at a time. Merge it with the old word on the
// next clock, holding ready low until the write completes. This keeps
// 256 commands in two 512 x 32 block RAMs without eight byte banks.
module v2_scratchpad #(
    parameter integer MEM_BYTES = 4096
)(
    input logic clk, rst_n,
    input logic req, wr,
    input logic [23:0] addr,
    input logic [63:0] wdata,
    input logic [7:0] wstrb,
    output logic ready, rvalid,
    output logic [63:0] rdata
);
    localparam integer WORD_BITS = $clog2(MEM_BYTES/8);
    (* syn_ramstyle = "block_ram" *) logic [63:0] ram [0:MEM_BYTES/8-1];
    logic pending;
    logic [WORD_BITS-1:0] write_addr;
    logic [63:0] write_data;
    logic [7:0] mask;

    // The command parser rejects invalid frames before issuing a request.
    // Also disallow truncated or unaligned addresses at the RAM interface.
    assign ready = rst_n && !pending && !(|addr[23:WORD_BITS+3]) && !(|addr[2:0]);
    wire accept = req && ready;
    wire [63:0] merged;
    for (genvar b=0; b<8; b=b+1) begin : bytes
        assign merged[8*b+:8] = mask[b] ? write_data[8*b+:8] : rdata[8*b+:8];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pending <= 0;
            rvalid <= 0;
        end else begin
            pending <= accept && wr;
            rvalid <= accept && !wr;
        end
    end
    always_ff @(posedge clk) begin
        if (accept) begin
            write_addr <= addr[WORD_BITS+2:3];
            write_data <= wdata;
            mask <= wstrb;
            rdata <= ram[addr[WORD_BITS+2:3]];
        end
        if (pending) ram[write_addr] <= merged;
    end
endmodule
