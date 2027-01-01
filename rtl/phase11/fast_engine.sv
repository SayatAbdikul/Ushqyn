// One RUN per tile. Byte windows: 0 activation, 8000 weights, A000
// bias + multiplier, A800 shifts, B000 activation map, C000 geometry.
module phase7_fast_engine (
    input logic clk,rst_n,start,abort_run,
    output logic busy,done, output logic [7:0] error_code,
    output logic [31:0] elapsed,
    input logic mem_req,mem_wr, input logic [15:0] mem_addr,
    input logic [7:0] mem_wstrb, input logic [63:0] mem_wdata,
    output logic [63:0] mem_rdata
);
    logic [127:0] cfg;
    logic [10:0] out_base;
    logic [7:0] zp;
    logic use_lut, classifier;
    // RUN consumes the page loaded since the last launch. The next
    // upload uses the other page, even if the current RUN is still busy.
    logic active_page;
    wire load_param = mem_req && mem_wr;
    wire wr = !busy && mem_req && mem_wr;
    always_ff @(posedge clk) if (wr) begin
        case (mem_addr)
            16'hc000: cfg[63:0] <= mem_wdata;
            16'hc008: cfg[127:64] <= mem_wdata;
            16'hc010: begin
                out_base<=mem_wdata[10:0]; zp<=mem_wdata[23:16];
                use_lut<=mem_wdata[24]; classifier<=mem_wdata[25];
            end
            default: ;
        endcase
    end
    wire addr_busy, addr_valid, addr_ready, addr_first, addr_last, addr_dw;
    wire [51:0] addresses;
    wire [11:0] weight;
    wire [1:0] offset;
    wire [3:0] mask;
    wire [7:0] pad, sides;
    wire [5:0] group_index;
    wire launch = start && !busy && !abort_run;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) active_page <= 0;
        else if (launch) active_page <= !active_page;
    phase7_issue generator (
        .clk(clk),.rst_n(rst_n),.flush(abort_run),.start(launch),.cfg(cfg),.busy(addr_busy),
        .in_valid(addr_valid),.in_ready(addr_ready),.in_first(addr_first),.in_last(addr_last),
        .in_depthwise(addr_dw),.in_a_addr(addresses),.in_w_addr(weight),
        .in_offset(offset),.in_mask(mask),.in_pad(pad),.in_sides(sides),.group_index(group_index)
    );
    // Hold addresses and the corresponding parameter reads together.
    wire tile_ready, tile_busy, out_valid;
    wire [3:0] out_index;
    wire [31:0] out_value;
    logic val,fst,lst,dw;
    logic [51:0] a;
    logic [11:0] w;
    logic [1:0] pos;
    logic [3:0] lanes;
    logic [7:0] padding, neighbor_mask;
    assign addr_ready = !val || tile_ready;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) val<=0;
        else if (abort_run) val<=0;
        else if (addr_ready) val<=addr_valid;
    always_ff @(posedge clk) if (addr_ready) begin
        fst<=addr_first; lst<=addr_last; dw<=addr_dw; a<=addresses;
        // Descriptor byte 15 bit 0 broadcasts one four-channel weight
        // word. All other operations retain their full weight stream.
        w<=cfg[120] ? 12'd0 : weight;
        pos<=offset; lanes<=mask; padding<=pad; neighbor_mask<=sides;
    end
    wire [127:0] bias, multiplier;
    wire [23:0] shift;
    logic [31:0] scales;
    logic [31:0] shifts [0:127];
    always_ff @(posedge clk) begin
        if (load_param && mem_addr[15:9]==7'h54) shifts[{!active_page,mem_addr[8:3]}]<=mem_wdata[31:0];
        if (addr_ready) scales<=shifts[{active_page,group_index}];
    end
    for (genvar i=0;i<4;i=i+1) begin : coefficients
        (* syn_ramstyle="block_ram" *) logic [63:0] coeff [0:127];
        logic [63:0] q;
        always_ff @(posedge clk) begin
            if (load_param && mem_addr[15:11]==5'h14 && mem_addr[4:3]==i)
                coeff[{!active_page,mem_addr[10:5]}]<=mem_wdata;
            if (addr_ready) q<=coeff[{active_page,group_index}];
        end
        assign bias[32*i+:32]=q[31:0];
        assign multiplier[32*i+:32]=q[63:32];
        assign shift[6*i+:6]=scales[8*i+:6];
    end
    // A lookup can encode a second activation quantization boundary.
    logic [31:0] mapped, raw;
    logic [3:0] idx;
    logic pending;
    for (genvar n=0;n<4;n=n+1) begin : maps
        wire [7:0] byte_in = out_value[8*n+:8];
        wire [7:0] lookup_value [0:7];
        for (genvar j=0;j<8;j=j+1) begin : lut_bytes
            logic [7:0] lut [0:31];
            always_ff @(posedge clk) if (wr && mem_addr[15:8]==8'hb0)
                lut[mem_addr[7:3]]<=mem_wdata[8*j+:8];
            assign lookup_value[j]=lut[byte_in[7:3]];
        end
        always_ff @(posedge clk) begin
            mapped[8*n+:8]<=lookup_value[byte_in[2:0]];
        end
    end
    always_ff @(posedge clk) begin
        // Pooling produces a single vector. Fill all unused spatial
        // slots with the output zero point, including the raw trace.
        raw <= cfg[7:0]==2 && out_index[3:2]!=0 ? {4{zp}} : out_value;
        idx <= out_index;
    end
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) pending<=0;
        else pending<=out_valid && !abort_run;
    // Four consecutive channels form a word. A classifier emits only the
    // first pixel of each block into a contiguous 2- or 12-score vector.
    logic [12:0] cursor;
    wire [31:0] value = use_lut ? mapped : raw;
    wire emit_word = pending && (!classifier || idx[3:2]==0);
    always_ff @(posedge clk) begin
        if (launch) cursor<={out_base,2'b0};
        else if (emit_word) cursor<=cursor+1'b1;
    end
    phase7_tile #(.ACC_BITS(21),.WEIGHT_DEPTH(2048)) tile (
        .clk(clk),.rst_n(rst_n),.flush(abort_run),.busy(tile_busy),
        .load_valid(load_param && mem_addr[15:13]==3'd4),.load_ready(),
        .load_weight(1'b1),.load_addr({1'b0,!active_page,mem_addr[12:3]}),.load_data(mem_wdata),
        // Only retained intermediates may use the alternate bank layout.
        // The pair of 32-bit write values is replicated across the bus.
        .wide(cfg[81]==cfg[80]),.read_xor(cfg[123:121]),.write_xor(busy ? cfg[126:124] : 3'b0),
        .in_valid(val),.in_ready(tile_ready),.in_first(fst),.in_last(lst),.in_depthwise(dw),
        .in_a_addr(a),.in_w_addr({active_page,w[10:0]}),.in_offset(pos),.in_mask(lanes),.in_pad(padding),
        .in_sides(neighbor_mask),.narrow(cfg[127] && cfg[7:0]==1),.compute(busy),
        .in_bias(bias),.in_multiplier(multiplier),.in_shift(shift),.in_zp({4{zp}}),
        .out_valid(out_valid),.out_ready(1'b1),.out_index(out_index),.out_value(out_value),
        .mem_req(busy ? emit_word : mem_req && !mem_addr[15]),.mem_wr(busy || mem_wr),
        .mem_addr(busy ? cursor[12:1] : mem_addr[14:3]),
        .mem_wdata(busy ? {2{value}} : mem_wdata),
        .mem_wstrb(busy ? (cursor[0] ? 8'hf0 : 8'h0f) : mem_wstrb),.mem_rdata(mem_rdata)
    );
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy<=0;done<=0;error_code<=0;elapsed<=0;
        end else begin
            done<=0;
            if (abort_run) begin busy<=0;error_code<=0;end
            else if (launch) begin busy<=1;elapsed<=0;error_code<=0;end
            else if (busy) begin
                elapsed<=elapsed+1;
                if (!addr_busy && !addr_valid && !val && !tile_busy && !pending) begin
                    busy<=0;done<=1;
                end
            end
        end
    end
endmodule
