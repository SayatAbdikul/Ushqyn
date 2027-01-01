// 64..1024-byte read bursts and 64-byte write bursts over the documented Gowin HS command interface.
// Read-ahead and byte-masked write combining preserve the single-beat host ABI.
// A dirty write line is drained before reads, address changes, refresh or idle
// timeout. port_busy includes buffered writes, so DMA completion is ordered.
module v2_hs_sdram_burst_port #(
    parameter integer CLOCK_HZ=20250000
) (
    input logic clk, clk_sdram, rst_n,
    input logic ext_req, ext_wr,
    input logic [23:0] ext_addr,
    input logic [63:0] ext_wdata,
    input logic [7:0] ext_wstrb,
    output logic ext_ready, ext_rvalid,
    output logic [63:0] ext_rdata,
    output logic port_busy, init_done, refresh_deadline_missed,
    output logic [7:0] debug_status,
    output logic O_sdram_clk, O_sdram_cke, O_sdram_cs_n,
    output logic O_sdram_cas_n, O_sdram_ras_n, O_sdram_wen_n,
    output logic [3:0] O_sdram_dqm,
    output logic [10:0] O_sdram_addr,
    output logic [1:0] O_sdram_ba,
    inout wire [31:0] IO_sdram_dq
);
    typedef enum logic [2:0] {IDLE, ACT_WAIT, RW_WAIT, READ_RETURN,
                              READ_FINISH, SETTLE, REF_WAIT} state_t;
    state_t state;
    logic cmd_en, cmd_ack, write_operation, ack_low, ack_seen;
    logic [2:0] cmd;
    logic [20:0] word_addr;
    logic [8:0] cycle_count;
    logic [7:0] data_len;
    logic [7:0] column;
    logic [31:0] low_word;
    logic [7:0] valid;
    logic [12:0] read_row;
    logic [3:0] settle_count;
    logic [31:0] read_word;
    logic [67:0] pairs[0:7];
    logic [63:0] write_mask;
    logic [16:0] write_tag;
    logic dirty, flush_pending;
    logic [4:0] idle_age;
    logic refresh_req, refresh_ack, refresh_deferred;
    logic [12:0] pending_refreshes;
    // A one-entry request register keeps the external address mux and
    // line comparisons off the client's ready path. Accepted writes count
    // as dirty immediately, including while the previous burst settles.
    logic queued, wr;
    logic [22:0] addr;
    logic [63:0] data;
    logic [7:0] strb;
    wire same_write_line = addr[22:6]==write_tag;
    wire available = init_done && state==IDLE && !refresh_req && !refresh_deferred &&
        (!dirty || (wr && same_write_line && !flush_pending && idle_age<15));
    // A rolling eight-pair buffer streams one 64-bit result every two
    // clocks. Commit the line tag and both halves atomically. A delayed
    // request for an evicted pair misses and retries after the burst.
    wire [67:0] pair_data = pairs[addr[5:3]];
    wire hit = valid[addr[5:3]] && read_row==addr[22:10] &&
               pair_data[67:64]==addr[9:6];
    assign ext_rdata = pair_data[63:0];
    assign ext_rvalid = queued && !wr && hit;
    // Length is in words minus one. Never cross a 256-word row, even
    // for a partial first line. UART byte accesses fetch one line.
    wire [3:0] extra_lines = strb[7:4]==4'hc && strb[3:0]>=addr[9:6] ?
                             strb[3:0]-addr[9:6] : 4'd0;
    wire write_dirty = dirty || (queued && wr);
    assign ext_ready = init_done && !queued;
    assign port_busy = state!=IDLE || dirty || queued || refresh_deferred;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) queued<=0;
        else if (ext_req && ext_ready) queued<=1;
        else if ((available && wr) || ext_rvalid) queued<=0;
    end
    always_ff @(posedge clk) if (ext_req && ext_ready) begin
        wr<=ext_wr;addr<=ext_addr[22:0];strb<=ext_wstrb;data<=ext_wdata;
    end
    assign debug_status = {init_done,cmd_ack,cmd_en,write_operation,state,refresh_req};
    wire [3:0] write_index = cycle_count[3:0];
    // Merge one masked pair per accepted write. Each byte has its
    // own distributed store. The controller reads the low and high
    // halves on consecutive clocks. Only write_mask needs a reset.
    wire [63:0] write_pair;
    wire merge = queued && wr && available;
    for (genvar b=0; b<8; b=b+1) begin : write_bytes
        (* syn_ramstyle = "distributed_ram" *) logic [7:0] lane [0:7];
        always_ff @(posedge clk)
            if (merge && strb[b]) lane[addr[5:3]] <= data[8*b+:8];
        assign write_pair[8*b+:8] = lane[write_index[3:1]];
    end
    wire [31:0] write_word = write_index[0] ? write_pair[63:32] : write_pair[31:0];
    wire [3:0] write_dqm = ~write_mask[{write_index,2'b0}+:4];
    v2_sdram_refresh #(.CLOCK_HZ(CLOCK_HZ)) scheduler (
        .clk(clk), .rst_n(rst_n), .init_done(init_done),
        .controller_idle(state==IDLE), .refresh_ack(refresh_ack),
        .refresh_req(refresh_req), .pending_refreshes(pending_refreshes),
        .refresh_deadline_missed(refresh_deadline_missed)
    );
    SDRAM_Controller_HS_Top controller (
        .O_sdram_clk(O_sdram_clk), .O_sdram_cke(O_sdram_cke),
        .O_sdram_cs_n(O_sdram_cs_n), .O_sdram_cas_n(O_sdram_cas_n),
        .O_sdram_ras_n(O_sdram_ras_n), .O_sdram_wen_n(O_sdram_wen_n),
        .O_sdram_dqm(O_sdram_dqm), .O_sdram_addr(O_sdram_addr),
        .O_sdram_ba(O_sdram_ba), .IO_sdram_dq(IO_sdram_dq),
        .I_sdrc_rst_n(rst_n), .I_sdrc_clk(clk), .I_sdram_clk(clk_sdram),
        .I_sdrc_cmd_en(cmd_en), .I_sdrc_cmd(cmd), .I_sdrc_precharge_ctrl(1'b1),
        .I_sdram_power_down(1'b0), .I_sdram_selfrefresh(1'b0),
        .I_sdrc_addr(word_addr), .I_sdrc_dqm(write_operation ? write_dqm : 4'b0),
        .I_sdrc_data(write_word), .I_sdrc_data_len(data_len),
        .O_sdrc_data(read_word), .O_sdrc_init_done(init_done), .O_sdrc_cmd_ack(cmd_ack)
    );
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE;cmd_en<=0;cmd<=7;word_addr<=0;cycle_count<=0;
            settle_count<=0;write_operation<=0;ack_low<=0;ack_seen<=0;
            write_mask<=0;write_tag<=0;valid<=0;data_len<=15;
            dirty<=0;flush_pending<=0;idle_age<=0;
            refresh_ack<=0;refresh_deferred<=0;
        end else begin
            cmd_en<=0;refresh_ack<=0;
            if (refresh_req) refresh_deferred<=1;
            if (dirty && state==IDLE && idle_age!=31) idle_age<=idle_age+1;
            case (state)
                IDLE: if (init_done) begin
                    if (dirty && (refresh_req || refresh_deferred || flush_pending || idle_age>=15 ||
                        (queued && (!wr || !same_write_line)))) begin
                        word_addr<={write_tag,4'b0};write_operation<=1;data_len<=15;
                        cmd<=3'b011;cmd_en<=1;state<=ACT_WAIT;
                    end else if (refresh_req || refresh_deferred) begin
                        cmd<=3'b001;cmd_en<=1;refresh_ack<=1;state<=REF_WAIT;
                        refresh_deferred<=0;
                    end else if (queued && available) begin
                        if (wr) begin
                            valid<=0;
                            write_tag<=addr[22:6];dirty<=1;idle_age<=0;
                            if (addr[5:3]==7) flush_pending<=1;
                            for (integer k=0;k<8;k=k+1) if (strb[k]) begin
                                write_mask[{addr[5:3],3'b0}+6'(k)]<=1;
                            end
                        end else if (!hit) begin
                            word_addr<={addr[22:6],4'b0};
                            read_row<=addr[22:10];
                            column<={addr[9:6],4'b0};
                            data_len<={extra_lines,4'hf};
                            valid<=0;write_operation<=0;
                            cmd<=3'b011;cmd_en<=1;state<=ACT_WAIT;
                        end
                    end
                end
                ACT_WAIT: if (cmd_ack) begin
                    cmd<=write_operation ? 3'b100 : 3'b101;cmd_en<=1;
                    cycle_count<=0;ack_low<=0;ack_seen<=0;state<=RW_WAIT;
                end
                RW_WAIT: begin
                    if (cycle_count!=511) cycle_count<=cycle_count+1;
                    if (!cmd_ack) ack_low<=1;
                    if (cmd_ack && ack_low) ack_seen<=1;
                    if (write_operation) begin
                        if (cmd_ack && ack_low && cycle_count>=16) begin
                            settle_count<=0;state<=SETTLE;
                        end
                    end else if (cycle_count>=4) begin
                        column<=column+1'b1;
                        if (!column[0]) low_word<=read_word;
                        else begin
                            pairs[column[3:1]]<={column[7:4],read_word,low_word};
                            valid[column[3:1]]<=1;
                        end
                        if (cycle_count==9'd4+{1'b0,data_len}) state<=READ_RETURN;
                    end
                end
                READ_RETURN: begin
                    state<=READ_FINISH;
                    if (cmd_ack && ack_low) ack_seen<=1;
                end
                READ_FINISH: if (ack_seen || (cmd_ack && ack_low)) begin
                    settle_count<=0;state<=SETTLE;
                end
                SETTLE: if (settle_count==15) begin
                    state<=IDLE;
                    if (write_operation) begin
                        dirty<=0;write_mask<=0;flush_pending<=0;idle_age<=0;
                    end
                end else settle_count<=settle_count+1;
                REF_WAIT: if (cmd_ack) state<=IDLE;
                default: state<=IDLE;
            endcase
        end
    end
endmodule
