// One RUN per tile. Byte windows: 0 activation, 8000 weights, A000
// packed bias, multiplier and shift, B000 activation map, C000 geometry.
module phase7_fast_engine (
    input logic clk,rst_n,start,abort_run,
    output logic busy,done, output logic [7:0] error_code,
    output logic [31:0] elapsed,
    input logic mem_req,mem_wr, input logic [15:0] mem_addr,
    input logic [7:0] mem_wstrb, input logic [63:0] mem_wdata,
    output logic [63:0] mem_rdata
);
    logic [127:0] cfg;
    logic [31:0] geometry;
    logic [10:0] out_base;
    logic [7:0] zp;
    logic use_lut, classifier, sparse_mode;
    wire single_pixel = cfg[47:40]>8;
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
                geometry <= mem_wdata[63:32];
                out_base<=mem_wdata[10:0]; zp<=mem_wdata[23:16];
                use_lut<=mem_wdata[24]; classifier<=mem_wdata[25];
                sparse_mode<=mem_wdata[31];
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
    // The DMA holds the address of the next word until it commits.
    // The core supplies an address above the activation window when
    // idle. A deferred write keeps its 16-byte row unavailable.
    logic deferred;
    logic [11:0] saved_addr;
    logic [63:0] saved_data;
    logic [11:0] input_limit;
    always_ff @(posedge clk) input_limit<=deferred ? {1'b0,saved_addr[11:1]} : mem_addr[15:4];
    phase7_issue generator (
        .input_limit(input_limit),
        .clk(clk),.rst_n(rst_n),.flush(abort_run),.start(launch && !sparse_mode),.cfg(cfg),.geometry(geometry),.busy(addr_busy),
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
    // Keep one additional request in flight. Bank arbitration can now
    // replay a colliding read without feeding the address counter in the
    // same cycle. The head is stable until all of its reads have issued.
    wire [88:0] request = {addr_first,addr_last,addr_dw,addresses,
        cfg[120] ? 12'd0 : weight,offset,mask,pad,sides};
    logic [88:0] skid;
    logic held;
    assign addr_ready = !held;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin val<=0; held<=0; end
        else if (abort_run) begin val<=0; held<=0; end
        else if (!val || tile_ready) begin
            val<=held || addr_valid;
            held<=0;
        end else if (addr_valid) held<=1;
    end
    always_ff @(posedge clk) begin
        if (!held) skid<=request;
        if (!val || tile_ready)
            {fst,lst,dw,a,w,pos,lanes,padding,neighbor_mask}<=held ? skid : request;
    end
    // Parameters follow the four-lane retirement stream. The tile
    // announces the next group one cycle before its first output.
    wire [5:0] param_group;
    wire [127:0] bias, multiplier;
    wire [23:0] shift;
    for (genvar i=0;i<4;i=i+1) begin : coefficients
        (* syn_ramstyle="block_ram" *) logic [63:0] coeff [0:127];
        logic [63:0] q;
        always_ff @(posedge clk) begin
            if (load_param && mem_addr[15:11]==5'h14 && mem_addr[4:3]==i)
                coeff[{!active_page,mem_addr[10:5]}]<=mem_wdata;
            q<=coeff[{active_page,param_group}];
        end
        // Pack each exact coefficient into one 64-bit word. Normal
        // biases are signed 26-bit. Large negative biases use the
        // 10 or 11 prefix with five zero bits below it.
        assign bias[32*i+:32] = q[26] ? {1'b1,q[25],5'd0,q[24:0]} :
                                         {{6{q[25]}},q[25:0]};
        assign multiplier[32*i+:32]={1'b0,q[62:32]};
        assign shift[6*i+:6]={q[63],q[31:27]};
    end
    // A lookup can encode a second activation quantization boundary.
    logic [31:0] mapped, raw;
    logic [3:0] idx;
    logic pending;
    // One 32-bit RAM per lane. Split each 64-bit upload across two
    // clocks. The DMA has at least one response clock between writes.
    wire map_start = wr && mem_addr[15:8]==8'hb0;
    logic map_tail;
    logic [4:0] map_row;
    logic [31:0] tail_data;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) map_tail<=0;
        else map_tail<=map_start && !abort_run;
    always_ff @(posedge clk) if (map_start) begin
        map_row<=mem_addr[7:3];
        tail_data<=mem_wdata[63:32];
    end
    wire [5:0] map_address = map_tail ? {map_row,1'b1} : {mem_addr[7:3],1'b0};
    wire [31:0] map_value = map_tail ? tail_data : mem_wdata[31:0];
    // synthesis translate_off
    always @(posedge clk) if (rst_n && map_tail && (map_start || launch))
        $fatal(1, "Overlapping activation table loads");
    // synthesis translate_on
    for (genvar n=0;n<4;n=n+1) begin : maps
        (* syn_ramstyle="block_ram" *) logic [31:0] lut [0:63];
        logic [31:0] entry;
        logic [1:0] lane;
        always_ff @(posedge clk) begin
            if (map_start || map_tail) lut[map_address]<=map_value;
            entry<=lut[out_value[8*n+2+:6]];
            lane<=out_value[8*n+:2];
        end
        assign mapped[8*n+:8]=entry[8*lane+:8];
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
    // Expand the single or paired output stream into the four-pixel
    // layout. Only real channels reach this counter, even for OC tails.
    logic [12:0] quartet;
    logic [4:0] oc4;
    logic [1:0] pixel_pair;
    wire [12:0] logical_cursor = sparse_mode ?
        quartet + {6'b0,oc4,pixel_pair} : cursor;
    // Advance the output address with the postprocessor. Register
    // the physical address alongside the mapped and raw results to
    // keep the sparse row addition off the activation write path.
    logic [12:0] write_cursor;
    wire select_word = out_valid && (!classifier || out_index[3:2]==0);
    always_ff @(posedge clk) write_cursor<=logical_cursor;
    wire [31:0] value = use_lut ? mapped : raw;
    wire emit_word = pending && (!classifier || idx[3:2]==0);
    always_ff @(posedge clk) begin
        if (launch) cursor<={out_base,2'b0};
        else if (select_word) cursor<=cursor+1'b1;
    end
    always_ff @(posedge clk) begin
        if (launch) begin
            quartet<={out_base,2'b0}; oc4<=0; pixel_pair<=0;
        end else if (select_word && sparse_mode) begin
            if (!single_pixel) pixel_pair[0]<=!pixel_pair[0];
            if (single_pixel || pixel_pair[0]) begin
                if (oc4==cfg[44:40]-1'b1) begin
                    oc4<=0;
                    if (single_pixel) pixel_pair<=pixel_pair+1'b1;
                    else pixel_pair[1]<=!pixel_pair[1];
                    if (pixel_pair[1]) begin
                        if (!single_pixel || pixel_pair[0])
                            quartet<=quartet+{6'd0,cfg[44:40],2'd0};
                    end
                end else oc4<=oc4+1'b1;
            end
        end
    end

    // During a packed RGB RUN the 64-bit DMA input and the 32-bit
    // result can use opposite pairs of banks. Output has priority.
    // At most two consecutive results occupy the same pair. DMA
    // arrivals are at least two clocks apart, so one deferred entry
    // suffices, even if another word arrives as the first commits.
    wire incoming = busy && mem_req && mem_wr && !mem_addr[15];
    wire [11:0] strip_addr = deferred ? saved_addr : mem_addr[14:3];
    wire [63:0] strip_data = deferred ? saved_data : mem_wdata;
    // Both compiled strips use bank mapping 3. Bank bit one is
    // XORed with bit four of the 16-byte row address.
    wire flip = write_cursor[6];
    wire blocked = emit_word && ((write_cursor[1]^flip)==strip_addr[0]);
    wire strip_valid = (incoming || deferred) && !blocked;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) deferred<=0;
        else if (abort_run) deferred<=0;
        else deferred<=(deferred && blocked) || (incoming && (deferred || blocked));
    always_ff @(posedge clk) if (incoming) begin
        saved_data<=mem_wdata;
        saved_addr<=mem_addr[14:3];
    end
    // synthesis translate_off
    always @(posedge clk) if (rst_n && !abort_run) begin
        if (incoming && deferred && blocked) $fatal(1, "RGB input queue overflow");
        if (incoming && (cfg[7:0]!=0 || !cfg[127] || mem_wstrb!=8'hff ||
                cfg[126:124]!=3)) $fatal(1, "Unexpected RGB transfer");
        if (!busy && deferred) $fatal(1, "Uncommitted RGB input");
    end
    // synthesis translate_on
    phase7_tile #(.ACC_BITS(21),.WEIGHT_DEPTH(2048)) tile (
        .clk(clk),.rst_n(rst_n),.flush(abort_run),.busy(tile_busy),
        .single_pixel(single_pixel), .strip_addr(strip_addr),
        .strip_data(strip_data), .strip_valid(strip_valid),
        .sp_base(cfg[114:104]),.sp_end(geometry[8:0]),
        .sp_groups(cfg[36:32]),.sp_kws(cfg[79:72]==5),.sp_stem(cfg[103:96]==83),
        .sparse_mode(sparse_mode),.launch(launch),
        .last_group(cfg[45:40]-1'b1),.param_group(param_group),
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
        .mem_addr(busy ? write_cursor[12:1] : mem_addr[14:3]),
        .mem_wdata(busy ? {2{value}} : mem_wdata),
        .mem_wstrb(busy ? (write_cursor[0] ? 8'hf0 : 8'h0f) : mem_wstrb),.mem_rdata(mem_rdata)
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
