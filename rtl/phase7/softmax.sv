// Small classifier epilogue. The sequencer owns the scratchpad exclusively
// until done. Reads and byte writes use the existing 64-bit host port.
// Only the current scalar is live. No second RAM or multiplier is needed.
module phase7_softmax (
    input logic clk, rst_n, start, abort_run,
    input logic [3:0] classes,
    input logic [14:0] scores, table_base, result,
    output logic busy, done, error,
    output logic req, wr,
    output logic [23:0] addr,
    output logic [63:0] wdata,
    output logic [7:0] wstrb,
    input logic ready, rvalid,
    input logic [63:0] rdata
);
    typedef enum logic [3:0] {IDLE, GET_SCORE, SCORE, GET_EXP, EXPONENT,
                              DIVIDE, ROUND_RESULT, STORE} state_t;
    typedef enum logic [1:0] {FIND_MAX, SUM, NORMALIZE} pass_t;
    state_t state;
    pass_t phase;
    logic [3:0] channel;
    logic signed [7:0] peak;
    logic [7:0] distance;
    logic [23:0] total, residue;
    logic [7:0] quotient;
    logic [2:0] bit_index;
    wire signed [7:0] sample = $signed(rdata[channel[2:0]*8+:8]);
    wire [31:0] value = distance[0] ? rdata[63:32] : rdata[31:0];
    wire last = channel+4'd1==classes;
    // 12 * 2^20 fits in 24 unsigned bits. Each step doubles a residue
    // smaller than total, so a 25-bit unsigned subtract suffices.
    wire [24:0] doubled = {residue,1'b0};
    wire [24:0] difference = doubled - {1'b0,total};
    wire ge = doubled >= {1'b0,total};
    assign busy = state!=IDLE;
    assign req = state==GET_SCORE || state==GET_EXP || state==STORE;
    assign wr = state==STORE;
    assign wstrb = 8'b1 << channel[2:0];
    assign wdata = {8{quotient ^ 8'h80}};
    always_comb begin
        addr = {9'd0,scores} + {20'd0,channel[3],3'd0};
        if (state==GET_EXP)
            addr = {9'd0,table_base} + {14'd0,distance[7:1],3'd0};
        if (state==STORE)
            addr = {9'd0,result} + {20'd0,channel[3],3'd0};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state<=IDLE;done<=0;error<=0;
        end else if (abort_run) begin
            state<=IDLE;done<=0;error<=0;
        end else begin
            done<=0;
            case (state)
                IDLE: if (start) begin
                    channel<=0;peak<=-8'sd128;total<=0;phase<=FIND_MAX;
                    error<=0;state<=GET_SCORE;
                end
                GET_SCORE: if (ready) state<=SCORE;
                SCORE: if (rvalid) begin
                    if (phase==FIND_MAX) begin
                        if (sample>peak) peak<=sample;
                        channel<=last ? 4'd0 : channel+4'd1;
                        if (last) phase<=SUM;
                        state<=GET_SCORE;
                    end else begin
                        distance<=peak-sample;
                        state<=GET_EXP;
                    end
                end
                GET_EXP: if (ready) state<=EXPONENT;
                EXPONENT: if (rvalid) begin
                    // The max class always contributes 1.0 in Q20. Reject
                    // malformed accessed entries before any possible divide.
                    if (value>1048576 || (distance==0 && value!=1048576)) begin
                        error<=1;done<=1;state<=IDLE;
                    end else if (phase==SUM) begin
                        total<=total+value[23:0];
                        channel<=last ? 4'd0 : channel+4'd1;
                        if (last) phase<=NORMALIZE;
                        state<=GET_SCORE;
                    end else if (value[23:0]==total) begin
                        quotient<=255;state<=STORE;
                    end else begin
                        residue<=value[23:0];bit_index<=0;quotient<=0;
                        state<=DIVIDE;
                    end
                end
                DIVIDE: begin
                    residue<=ge ? difference[23:0] : doubled[23:0];
                    quotient<={quotient[6:0],ge};
                    bit_index<=bit_index+3'd1;
                    if (bit_index==7) state<=ROUND_RESULT;
                end
                ROUND_RESULT: begin
                    if (ge && quotient!=255) quotient<=quotient+8'd1;
                    state<=STORE;
                end
                STORE: if (ready) begin
                    if (last) begin done<=1;state<=IDLE;end
                    else begin channel<=channel+4'd1;state<=GET_SCORE;end
                end
                default: begin error<=1;done<=1;state<=IDLE;end
            endcase
        end
    end
endmodule
