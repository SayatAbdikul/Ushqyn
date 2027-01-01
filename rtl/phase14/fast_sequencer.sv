// Phase 14 double-buffered DMA/compute command list. Program: 256 x 16 bytes in BSRAM.
// Words: {opcode, flags, reserved16}, arg0, arg1, arg2 (little endian).
// 0 HALT; 1 DMA (flags[0]=to SRAM, ext, SRAM, bytes);
// 2 RUN (0, 0x80000000, 0); 3 WAIT (flags: engine=1,DMA=2).
// 4 SCORE_MARK (all arguments zero). Replaces the old score-only HALT.
// 5 SOFTMAX (flags=class count, score address, Q20 table address, result address).
module phase7_tile_sequencer (
    input logic clk, rst_n, start, abort_run,
    input logic [10:0] start_index,
    output logic busy, abort_units,
    output logic [7:0] error_code,
    output logic [31:0] elapsed, engine_cycles, dma_cycles, overlap_cycles,
    output logic [31:0] score_cycles,
    output logic sm_start,
    output wire [3:0] sm_classes,
    output wire [14:0] sm_scores, sm_table, sm_result,
    input logic sm_done, sm_error,
    output logic [11:0] command_index,
    input logic host_req, host_wr,
    input logic [23:0] host_addr,
    input logic [63:0] host_wdata,
    input logic [7:0] host_wstrb,
    output logic host_ready, host_rvalid,
    output logic [63:0] host_rdata,
    output logic engine_start,
    output logic [23:0] engine_pc,
    input logic engine_busy,
    input logic [7:0] engine_error,
    output logic dma_start, dma_to_sram,
    output logic [23:0] dma_ext, dma_sram,
    output logic [31:0] dma_length,
    input logic dma_busy,
    input logic [7:0] dma_error
);
    typedef enum logic [3:0] {IDLE, FETCH0, READ0, FETCH1, READ1,
                              EXECUTE, ADVANCE, DRAIN, SOFTMAX} state_t;
    state_t state;
    logic [63:0] low_word, high_word;
    logic memory_req, memory_ready, memory_rvalid;
    logic [63:0] memory_rdata;
    wire fetching = state == FETCH0 || state == FETCH1;
    wire [7:0] op = low_word[7:0];
    wire [7:0] flags = low_word[15:8];
    wire [31:0] arg0 = low_word[63:32];
    wire [31:0] arg1 = high_word[31:0];
    wire [31:0] arg2 = high_word[63:32];
    wire [32:0] dma_end = {1'b0,arg1} + {1'b0,arg2};
    // Only aligned loads wholly inside the shadow parameter windows
    // may pass an earlier RUN. All other commands retain their fences.
    // A RUN immediately after either packed RGB input DMA may start
    // while the input is arriving. The issuer checks each window first.
    // A WAIT or any other intervening command cancels the permission.
    logic strip;
    wire rgb_load = flags==1 && ((arg1==4096 && arg2==16704) ||
                                 (arg1==12544 && arg2==12096));
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) strip<=0;
        else if (!busy || abort_run) strip<=0;
        else if (state==ADVANCE) strip<=op==1 && rgb_load;
    wire shadow_load = flags == 1 && arg1 >= 32768 && dma_end <= 43520 &&
                       arg2[2:0] == 0;
    assign sm_classes = flags[3:0];
    assign sm_scores = arg0[14:0];
    assign sm_table = arg1[14:0];
    assign sm_result = arg2[14:0];
    // Scratch vectors reserve a whole number of 64-bit words.
    wire [15:0] score_end = {1'b0,sm_scores} + (flags==2 ? 16'd8 : 16'd16);
    wire [15:0] result_end = {1'b0,sm_result} + (flags==2 ? 16'd8 : 16'd16);
    wire [15:0] table_end = {1'b0,sm_table} + 16'd1024;
    wire sm_layout_ok = (flags==2 || flags==12) &&
        (arg0[31:15]|arg1[31:15]|arg2[31:15])==0 &&
        (arg0[2:0]|arg1[2:0]|arg2[2:0])==0 &&
        score_end<=32768 && table_end<=32768 && result_end<=32768 &&
        (score_end<={1'b0,sm_table} || table_end<={1'b0,sm_scores}) &&
        (score_end<={1'b0,sm_result} || result_end<={1'b0,sm_scores}) &&
        (result_end<={1'b0,sm_table} || table_end<={1'b0,sm_result});
    assign memory_req = busy ? fetching : host_req;
    assign host_ready = !busy && memory_ready;
    assign host_rvalid = !busy && memory_rvalid;
    assign host_rdata = memory_rdata;
    v2_scratchpad #(.MEM_BYTES(4096)) program_memory (
        .clk(clk), .rst_n(rst_n), .req(memory_req),
        .wr(!busy && host_wr),
        .addr(busy ? {12'b0,command_index[7:0],(state==FETCH1),3'b0} :
                       {9'b0,host_addr[14:0]}),
        .wdata(host_wdata), .wstrb(host_wstrb),
        .ready(memory_ready), .rvalid(memory_rvalid), .rdata(memory_rdata)
    );
    task automatic fail(input logic [7:0] code);
        begin error_code <= code; abort_units <= 1; state <= DRAIN; score_cycles<=0; end
    endtask
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE;busy<=0;abort_units<=0;error_code<=0;
            elapsed<=0;engine_cycles<=0;dma_cycles<=0;overlap_cycles<=0;
            score_cycles<=0;sm_start<=0;
            command_index<=0;low_word<=0;high_word<=0;
            engine_start<=0;engine_pc<=0;dma_start<=0;dma_to_sram<=0;
            dma_ext<=0;dma_sram<=0;dma_length<=0;
        end else begin
            engine_start<=0;dma_start<=0;abort_units<=0;sm_start<=0;
            if (busy) begin
                elapsed<=elapsed+1;
                if (engine_busy || state==SOFTMAX) engine_cycles<=engine_cycles+1;
                if (dma_busy) dma_cycles<=dma_cycles+1;
                if (engine_busy && dma_busy) overlap_cycles<=overlap_cycles+1;
            end
            if (abort_run) begin
                if (busy) fail(8'd6);
                else begin error_code<=0;score_cycles<=0;end
            end else if (busy && state!=DRAIN && elapsed==32'h7fffffff)
                fail(8'd7);
            else case (state)
                IDLE: if (start) begin
                    busy<=1;error_code<=0;elapsed<=0;engine_cycles<=0;score_cycles<=0;
                    dma_cycles<=0;overlap_cycles<=0;command_index<={1'b0,start_index};
                    if (|start_index[10:8]) fail(8'd1);
                    else state<=FETCH0;
                end
                FETCH0: if (memory_ready) state<=READ0;
                READ0: if (memory_rvalid) begin low_word<=memory_rdata;state<=FETCH1;end
                FETCH1: if (memory_ready) state<=READ1;
                READ1: if (memory_rvalid) begin high_word<=memory_rdata;state<=EXECUTE;end
                EXECUTE: begin
                    if (low_word[31:16]!=0) fail(8'd10);
                    else case (op)
                        0: if (!engine_busy && !dma_busy) begin
                            if (engine_error!=0 || dma_error!=0)
                                fail(engine_error!=0 ? engine_error : dma_error);
                            else begin busy<=0;state<=IDLE;end
                        end
                        1: if (!dma_busy && (!engine_busy || shadow_load)) begin
                            if (flags>1 || arg0>=8388608 || arg0[2:0]!=0 ||
                                arg1[2:0]!=0 || arg2==0 || dma_end>65536 ||
                                {1'b0,arg0}+{1'b0,arg2}>8388608) fail(8'd1);
                            else begin
                                dma_to_sram<=flags[0];dma_ext<=arg0[23:0];
                                dma_sram<=arg1[23:0];dma_length<=arg2;
                                dma_start<=1;state<=ADVANCE;
                            end
                        end
                        2: if (!engine_busy && (!dma_busy || strip)) begin
                            // A fast descriptor lives in the engine register window.
                            // The host writes it via DMA before each launch.
                            if (flags!=0 || arg0!=0 || arg1!=32'h80000000 || arg2!=0)
                                fail(8'd1);
                            else begin engine_start<=1;state<=ADVANCE;end
                        end
                        3: if ((!flags[0] || !engine_busy) && (!flags[1] || !dma_busy)) begin
                            if ((flags[0] && engine_error!=0) || (flags[1] && dma_error!=0))
                                fail(flags[0] && engine_error!=0 ? engine_error : dma_error);
                            else state<=ADVANCE;
                        end
                        4: if (!engine_busy && !dma_busy) begin
                            if (engine_error!=0 || dma_error!=0)
                                fail(engine_error!=0 ? engine_error : dma_error);
                            else if (flags!=0 || arg0!=0 || arg1!=0 || arg2!=0 || score_cycles!=0)
                                fail(8'd10);
                            else begin score_cycles<=elapsed+1;state<=ADVANCE;end
                        end
                        5: if (!engine_busy && !dma_busy) begin
                            if (engine_error!=0 || dma_error!=0)
                                fail(engine_error!=0 ? engine_error : dma_error);
                            else if (!sm_layout_ok || score_cycles==0) fail(8'd1);
                            else begin sm_start<=1;state<=SOFTMAX;end
                        end
                        default: fail(8'd10);
                    endcase
                end
                SOFTMAX: if (sm_done) begin
                    if (sm_error) fail(8'd1);
                    else state<=ADVANCE;
                end
                ADVANCE: if (command_index==255) fail(8'd7);
                         else begin command_index<=command_index+1;state<=FETCH0;end
                DRAIN: if (!engine_busy && !dma_busy) begin busy<=0;state<=IDLE;end
                default: fail(8'd10);
            endcase
        end
    end
endmodule
