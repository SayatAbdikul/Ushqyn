// Fast build of the regular tiled-core interface. The array exposes its own
// 64 KiB unified address space with a synchronous one-cycle read. During a RUN
// the engine owns activations and the active parameter page. While idle, DMA or the existing host port
// (including the Softmax client) can issue a request.
module v2_tiled_core (
    input logic clk, rst_n,
    input logic engine_start, engine_abort,
    input logic [23:0] engine_start_pc,
    output logic engine_busy, engine_done,
    output logic [7:0] engine_error,
    output logic [31:0] engine_elapsed,
    output logic [31:0] compute_cycles, wait_cycles, control_cycles,
    output logic [31:0] useful_macs, read_bytes, write_bytes, layer_count,
    input logic dma_start, dma_abort, dma_to_sram,
    input logic [23:0] dma_sram_base, dma_ext_base,
    input logic [31:0] dma_length,
    output logic dma_busy, dma_done,
    output logic [7:0] dma_error,
    output logic [31:0] dma_bytes_copied,
    input logic host_req, host_wr,
    input logic [23:0] host_addr,
    input logic [63:0] host_wdata,
    input logic [7:0] host_wstrb,
    output logic host_ready, host_rvalid,
    output logic [63:0] host_rdata,
    output logic ext_req, ext_wr,
    output logic [23:0] ext_addr,
    output logic [63:0] ext_wdata,
    output logic [7:0] ext_wstrb,
    input logic ext_ready, ext_rvalid,
    input logic [63:0] ext_rdata
);

    logic dreq, dwr, dready, drvalid;
    logic [23:0] daddr;
    logic [63:0] dwdata, rdata;
    logic [7:0] dstrb;
    logic [31:0] dma_physical_read_bytes;
    wire idle = !engine_busy && !engine_start;
    // The sequencer fences every other DMA region. The port is always
    // ready for accepted external reads, including simultaneous compute.
    wire load_page = dwr && daddr >= 24'h008000 && daddr < 24'h00aa00;
    // Only an aligned RGB transfer can span a launch. It can also
    // write on the launch cycle before the first window is issued.
    wire strip_write = dwr && !daddr[15];
    assign dready = (idle || load_page || strip_write) && dreq;
    assign host_ready = idle && host_req && !dma_busy && !dma_start;
    logic h_req, h_wr, h_return;
    logic [15:0] h_addr;
    logic [63:0] h_wdata;
    logic [7:0] h_strb;
    always_ff @(posedge clk) begin
        host_rdata <= rdata;
        h_wr <= host_wr;
        h_addr <= host_addr[15:0];
        h_wdata <= host_wdata;
        h_strb <= host_wstrb;
    end
    // synthesis translate_off
    always_ff @(posedge clk) if (h_req && (dma_busy || engine_busy))
        $fatal(1,"Concurrent host and sequencer access");
    // synthesis translate_on
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            drvalid <= 0;
            host_rvalid <= 0; h_req <= 0; h_return <= 0;
        end else begin
            drvalid <= dready && !dwr;
            h_req <= host_ready; h_return <= h_req && !h_wr; host_rvalid <= h_return;
        end
    end

    // SEQ4 provides the run-level counters. These per-call profiling fields
    // are reserved in the fast build. Only PC zero is valid on the sequencer.
    assign compute_cycles = 0;
    assign wait_cycles = 0;
    assign control_cycles = 0;
    assign useful_macs = 0;
    assign read_bytes = 0;
    assign write_bytes = 0;
    assign layer_count = 0;

    phase7_fast_engine engine (
        .clk(clk), .rst_n(rst_n), .start(engine_start), .abort_run(engine_abort),
        .busy(engine_busy), .done(engine_done), .error_code(engine_error),
        .elapsed(engine_elapsed),
        .mem_req(dready || h_req), .mem_wr(dma_busy ? dwr : h_wr),
        .mem_addr(dma_busy ? daddr[15:0] : engine_busy ? 16'hffff : h_addr),
        .mem_wstrb(dma_busy ? dstrb : h_strb),
        .mem_wdata(dma_busy ? dwdata : h_wdata),
        .mem_rdata(rdata)
    );

    v2_tile_dma #(.SRAM_BYTES(65536)) dma (
        .clk(clk), .rst_n(rst_n), .start(dma_start), .abort_run(dma_abort),
        .to_sram(dma_to_sram), .sram_base(dma_sram_base),
        .ext_base(dma_ext_base), .length_bytes(dma_length),
        .busy(dma_busy), .done(dma_done), .error_code(dma_error),
        .bytes_copied(dma_bytes_copied),
        .physical_read_bytes(dma_physical_read_bytes),
        .sram_req(dreq), .sram_wr(dwr), .sram_addr(daddr),
        .sram_wdata(dwdata), .sram_wstrb(dstrb),
        .sram_ready(dready), .sram_rvalid(drvalid), .sram_rdata(rdata),
        .ext_req(ext_req), .ext_wr(ext_wr), .ext_addr(ext_addr),
        .ext_wdata(ext_wdata), .ext_wstrb(ext_wstrb),
        .ext_ready(ext_ready), .ext_rvalid(ext_rvalid), .ext_rdata(ext_rdata)
    );
endmodule
