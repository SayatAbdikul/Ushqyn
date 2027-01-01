// Test-only top. The control run masks the optional DMA read hint. It
// leaves addresses, masks on writes and all memory timings unchanged.
// No UART bit timing, PLL, physical SDRAM clock phase or pin delays are modeled.
module phase7_memory #(
    parameter integer CLOCK_HZ=67500000,
    parameter bit SINGLE_LINE=0
)(
    input logic clk, rst_n, rx_valid, tx_ready,
    input logic [7:0] rx_data,
    output logic tx_valid,
    output logic [7:0] tx_data,
    output logic queued, ext_rvalid,
    output logic seq_busy, init_done, refresh_deadline_missed, write_dirty,
    output logic [31:0] score_cycles,
    output logic ext_req, ext_wr, ext_ready, cmd_en,
    output logic [23:0] ext_addr,
    output logic [7:0] ext_wstrb,
    output logic [2:0] cmd,
    input logic [20:0] probe_word,
    output logic [31:0] probe_data
);
    logic [63:0] ext_wdata, ext_rdata;
    logic port_busy;
    assign queued = port.queued;
    wire [31:0] dq;

    phase7_uart_burst_bridge bridge (
        .clk, .rst_n, .rx_valid, .rx_data, .tx_ready, .tx_valid, .tx_data,
        .ext_req, .ext_wr, .ext_addr, .ext_wdata, .ext_wstrb, .ext_ready,
        .ext_rvalid, .ext_rdata, .memory_initialized(init_done),
        .memory_port_busy(port_busy), .engine_busy(), .dma_busy()
    );
    v2_hs_sdram_burst_port #(.CLOCK_HZ(CLOCK_HZ)) port (
        .clk, .clk_sdram(clk), .rst_n, .ext_req, .ext_wr, .ext_addr,
        .ext_wdata, .ext_wstrb(SINGLE_LINE && !ext_wr ? 8'd0 : ext_wstrb),
        .ext_ready, .ext_rvalid, .ext_rdata,
        .port_busy, .init_done, .refresh_deadline_missed, .debug_status(),
        .O_sdram_clk(), .O_sdram_cke(), .O_sdram_cs_n(), .O_sdram_cas_n(),
        .O_sdram_ras_n(), .O_sdram_wen_n(), .O_sdram_dqm(), .O_sdram_addr(),
        .O_sdram_ba(), .IO_sdram_dq(dq)
    );
    assert property (@(posedge clk) disable iff (!rst_n)
        SINGLE_LINE && cmd_en && cmd==5 |-> port.data_len==15);
    assert property (@(posedge clk) disable iff (!rst_n)
        ext_rvalid |-> queued && !port.wr && !write_dirty);
    assert property (@(posedge clk) disable iff (!rst_n)
        ext_req && !ext_wr && bridge.dma_busy |-> ext_wstrb[7:4]==4'hc &&
        ext_wstrb[3:0]>=ext_addr[9:6]);
    assert property (@(posedge clk) disable iff (!rst_n)
        ext_req && !ext_wr && !bridge.dma_busy |-> $onehot(ext_wstrb));
    assign seq_busy = bridge.seq_busy;
    assign score_cycles = bridge.score_cycles;
    assign cmd_en = port.cmd_en;
    assign cmd = port.cmd;
    assign write_dirty = port.write_dirty;
    assign probe_data = port.controller.memory[probe_word];

    assert property (@(posedge clk) disable iff (!rst_n)
        queued |-> !ext_ready && port_busy);
    assert property (@(posedge clk) disable iff (!rst_n)
        bridge.engine_busy && bridge.core.dreq |-> bridge.core.dwr &&
            ((bridge.core.daddr >= 24'h008000 && bridge.core.daddr < 24'h00aa00) ||
             (bridge.core.engine.cfg[127] && bridge.core.engine.cfg[7:0]==0 &&
              bridge.core.daddr >= bridge.seq_dma_sram && bridge.core.daddr < 24'd24640 &&
              bridge.core.daddr < bridge.seq_dma_sram + bridge.seq_dma_length[23:0] &&
              ((bridge.seq_dma_sram==4096 && bridge.seq_dma_length==16704) ||
               (bridge.seq_dma_sram==12544 && bridge.seq_dma_length==12096)))) &&
            bridge.core.dready && bridge.core.dstrb == 8'hff);
    assert property (@(posedge clk) disable iff (!rst_n)
        ext_req && !ext_ready |=> ext_req && $stable({ext_wr, ext_addr, ext_wstrb, ext_wdata}));
    assert property (@(posedge clk) disable iff (!rst_n)
        ext_req && ext_ready |-> !ext_addr[23] && ext_addr[2:0]==3'b000);
endmodule
