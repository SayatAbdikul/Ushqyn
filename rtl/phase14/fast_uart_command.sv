// Phase 14 fast build with 4 KiB command RAM. Extension of the frozen v2 stop-and-wait interface.
// Legacy commands remain unchanged. FEATURES (8) is a safe capability probe;
// BURST_WRITE (9) accepts at most 256 bytes in the SDRAM window only. Every
// byte is buffered until the complete frame CRC passes, then committed.
module phase7_uart_burst_command #(
    parameter integer TIMEOUT_CYCLES=target_pkg::RX_TIMEOUT,
    parameter bit TILED_MEM_MAP=0
)(
    input logic clk,rst_n,
    input logic rx_valid, input logic [7:0] rx_data,
    output logic tx_valid, output logic [7:0] tx_data, input logic tx_ready,
    output logic start, abort_run, clear_counters, output logic [23:0] start_pc,
    input logic busy, input logic [7:0] core_error,
    input logic mmio_while_busy,
    input logic [31:0] elapsed,compute_cycles,wait_cycles,control_cycles,useful_macs,read_bytes,write_bytes,layer_count,
    output logic mem_req,mem_wr,output logic [23:0] mem_addr,
    output logic [63:0] mem_wdata,output logic [7:0] mem_wstrb,
    input logic mem_ready,mem_rvalid,input logic [63:0] mem_rdata,
    output logic [31:0] protocol_errors
);
    import target_pkg::*;
    localparam [7:0] CAPS=1,READ=2,WRITE=3,RUN=4,STATUS=5,ABORT=6,RESET=7,
                     FEATURES=8,BURST_WRITE=9;
    localparam integer MAX_BURST=256;
    typedef enum logic [3:0] {SYNC0,SYNC1,HEADER,PAYLOAD,CRC0,CRC1,DISPATCH,MREQ,MWAIT,RESPONSE,TX_GAP,DRAIN,COMMIT_READ} state_t;
    state_t state;
    logic [7:0] header[0:7];
    // A stop-and-wait transaction has either a request payload or a
    // read response. Both use the same synchronous byte RAM as burst writes.
    // Keep the 256-byte frame buffer in distributed RAM to free a weight bank.
    (* syn_ramstyle = "distributed_ram" *) logic [7:0] data [0:MAX_BURST-1];
    logic [7:0] buffer_byte;
    logic [303:0] status_bytes;
    logic dispatch_busy, dispatch_mmio;
    logic [8:0] index,transfer_index;
    logic [15:0] crc,rx_crc,tx_crc;
    logic [31:0] timeout_count;
    logic [16:0] drain_remaining;
    logic [7:0] response_status;
    logic [6:0] response_length,tx_index;
    wire [7:0] cmd=header[1];
    wire [15:0] length={header[7],header[6]};
    wire [23:0] address={header[5],header[4],header[3]};
    wire [24:0] transfer_end={1'b0,address}+{9'b0,length};
    wire tiled_transfer_valid=
        (address<24'h008000 && transfer_end<=25'h008000) ||
        (address>=24'h400000 && address<24'h400020 &&
         transfer_end<=25'h400020) ||
        (cmd==READ && address>=24'h410020 && address<24'h410028 &&
         transfer_end<=25'h410028) ||
        (address>=24'h410000 && address<24'h410020 &&
         transfer_end<=25'h410020) ||
        (address>=24'h500000 && address<24'h501000 &&
         transfer_end<=25'h501000) ||
        (address>=24'h800000 && transfer_end<=25'h1000000);
    wire tiled_busy_mmio_write = TILED_MEM_MAP && dispatch_mmio &&
        cmd==WRITE && address>=24'h400000 && address<24'h400020 &&
        transfer_end<=25'h400020;
    // Registered byte pointer avoids a carry chain into the memory mux.
    logic [23:0] transfer_addr;
    always_ff @(posedge clk) begin
        if (state == DISPATCH) transfer_addr <= address;
        else if ((state == MREQ && mem_ready && cmd != READ) ||
                 (state == MWAIT && mem_rvalid))
            transfer_addr <= transfer_addr + 1'b1;
    end
    // The command is validated at CRC1. Snapshot access permissions then
    // so a live engine status net does not fan out into response control.
    always_ff @(posedge clk) begin
        dispatch_busy <= busy;
        dispatch_mmio <= mmio_while_busy;
    end
    // Separate byte selection from payload fanout. transfer_index
    // still points to the accepted request until COMMIT_READ.
    logic [7:0] read_byte;
    always_ff @(posedge clk) if (state==MWAIT && mem_rvalid)
        read_byte <= mem_rdata[transfer_addr[2:0]*8+:8];

    logic [7:0] send_byte;
    localparam [111:0] CAPABILITIES = {8'h80,16'd0,8'd1,16'(TARGET_ID),
        8'(ADDR_BITS),24'(MEM_BYTES),8'(MAX_TRANSFER),8'(LANES),8'(DESC_VERSION),8'(NUMERICS)};
    localparam [31:0] FEATURE_BYTES = {16'(MAX_BURST),8'h57,8'h42};
    wire [6:0] offset = tx_index - 7'd11;
    integer i;
    function automatic [15:0] crc_byte(input [15:0] c,input [7:0] b);
        reg [15:0] t;
        begin t=c^{b,8'b0};for(integer k=0;k<8;k=k+1)t=t[15]?(t<<1)^16'h1021:(t<<1);crc_byte=t;end
    endfunction
    task automatic respond(input logic [7:0] status,input logic [6:0] size);
        begin response_status<=status;response_length<=size;tx_index<=0;tx_crc<=16'hffff;state<=TX_GAP;end
    endtask
    always_comb begin
        mem_req=state==MREQ;mem_wr=cmd==WRITE||cmd==BURST_WRITE;mem_addr={transfer_addr[23:3],3'b0};
        mem_wstrb=8'b1<<transfer_addr[2:0];
        mem_wdata={8{cmd==READ ? 8'd0 : buffer_byte}};
        start_pc=address;
        send_byte=0;
        case(tx_index)
            0:send_byte=8'ha5;
            1:send_byte=8'h5a;
            2:send_byte=8'(PROTOCOL_VERSION);
            3:send_byte=cmd|8'h80;
            4:send_byte=header[2];
            5:send_byte=header[3];
            6:send_byte=header[4];
            7:send_byte=header[5];
            8:send_byte={1'b0,response_length};
            9:send_byte=0;
            10:send_byte=response_status;
            default:begin
                if(tx_index<10+response_length) begin
                    case (cmd)
                        CAPS: send_byte=CAPABILITIES[offset[3:0]*8+:8];
                        FEATURES: send_byte=FEATURE_BYTES[offset[1:0]*8+:8];
                        STATUS: send_byte=status_bytes[offset[5:0]*8+:8];
                        default: send_byte=buffer_byte;
                    endcase
                end
                else if(tx_index==10+response_length)send_byte=tx_crc[7:0];
                else send_byte=tx_crc[15:8];
            end
        endcase
        tx_valid=state==RESPONSE;
    end
    // Separate the response byte mux from the CRC feedback path.
    always_ff @(posedge clk) if (state==TX_GAP) tx_data <= send_byte;
    // Read a cycle before use. A stalled write keeps its current byte.
    // TX_GAP consumes the value selected on the previous TX handshake.
    wire [7:0] next_byte = state==DISPATCH ? 8'd0 :
        state==MREQ ? transfer_index[7:0]+{7'b0,mem_ready} :
        {1'b0,offset+{6'b0,state==RESPONSE && tx_ready}};
    always_ff @(posedge clk) begin
        if(state==PAYLOAD && rx_valid)
            data[index[7:0]]<=rx_data;
        else if(state==COMMIT_READ)
            data[transfer_index[7:0]]<=read_byte;
        else buffer_byte<=data[next_byte];
        if(state==DISPATCH)
            status_bytes<={protocol_errors,layer_count,write_bytes,read_bytes,useful_macs,
                           control_cycles,wait_cycles,compute_cycles,elapsed,core_error,7'b0,busy};
    end
    always_ff @(posedge clk or negedge rst_n)begin
        if(!rst_n)begin
            state<=SYNC0;index<=0;transfer_index<=0;crc<=16'hffff;rx_crc<=0;tx_crc<=16'hffff;timeout_count<=0;drain_remaining<=0;protocol_errors<=0;
            start<=0;abort_run<=0;clear_counters<=0;response_status<=0;response_length<=0;tx_index<=0;
            for(i=0;i<8;i=i+1)header[i]<=0;
        end else begin
            start<=0;abort_run<=0;clear_counters<=0;
            if(state==SYNC1||state==HEADER||state==PAYLOAD||state==CRC0||state==CRC1||state==DRAIN)begin
                if(rx_valid)timeout_count<=0;else timeout_count<=timeout_count+1;
            end else timeout_count<=0;
            if(timeout_count>=TIMEOUT_CYCLES-1)begin state<=SYNC0;timeout_count<=0;protocol_errors<=protocol_errors+1;end
            else case(state)
                SYNC0:if(rx_valid&&rx_data==8'ha5)state<=SYNC1;
                SYNC1:if(rx_valid)begin if(rx_data==8'h5a)begin state<=HEADER;index<=0;crc<=16'hffff;end else if(rx_data!=8'ha5)state<=SYNC0;end
                HEADER:if(rx_valid)begin
                    header[index[2:0]]<=rx_data;crc<=crc_byte(crc,rx_data);
                    if(index==7)begin
                        index<=0;
                        if((cmd==WRITE&&{rx_data,header[6]}>16'(MAX_TRANSFER))||
                           (cmd==BURST_WRITE&&{rx_data,header[6]}>16'(MAX_BURST)))begin
                            drain_remaining<={1'b0,rx_data,header[6]}+17'd2;state<=DRAIN;
                        end else if((cmd==WRITE||cmd==BURST_WRITE)&&{rx_data,header[6]}!=0)state<=PAYLOAD;
                        else state<=CRC0;
                    end
                    else index<=index+9'd1;
                end
                PAYLOAD:if(rx_valid)begin
                    crc<=crc_byte(crc,rx_data);
                    if(16'(index)+16'd1==length)state<=CRC0;
                    else index<=index+9'd1;
                end
                DRAIN:if(rx_valid)begin
                    if(drain_remaining==1)begin protocol_errors<=protocol_errors+1;respond(8'd4,1);end
                    else drain_remaining<=drain_remaining-17'd1;
                end
                CRC0:if(rx_valid)begin rx_crc[7:0]<=rx_data;state<=CRC1;end
                CRC1:if(rx_valid)begin if({rx_data,rx_crc[7:0]}!=crc)begin protocol_errors<=protocol_errors+1;respond(8'd1,1);end else state<=DISPATCH;end
                DISPATCH:begin
                    if(header[0]!=8'(PROTOCOL_VERSION))respond(8'd2,1);
                    else if(cmd==CAPS&&length==0)respond(0,TILED_MEM_MAP ? 15 : 11);
                    else if(cmd==STATUS&&length==0)respond(0,39);
                    else if(cmd==FEATURES&&length==0&&TILED_MEM_MAP)respond(0,5);
                    else if((cmd==ABORT||cmd==RESET)&&length==0)begin abort_run<=1;if(cmd==RESET)begin protocol_errors<=0;clear_counters<=1;end respond(0,1);end
                    else if(cmd==RUN&&length==0)begin
                        if(dispatch_busy)respond(8'd3,1);
                        else if(address[5:0]!=0||{8'b0,address}>MEM_BYTES-64)respond(8'd4,1);
                        else begin start<=1;respond(0,1);end
                    end else if(cmd==READ||cmd==WRITE||cmd==BURST_WRITE)begin
                        if(dispatch_busy && !tiled_busy_mmio_write)respond(8'd3,1);
                        else if(length==0||
                                (cmd==BURST_WRITE ?
                                    (!TILED_MEM_MAP||length>16'(MAX_BURST)||
                                     address<24'h800000||transfer_end>25'h1000000) :
                                    (length>16'(MAX_TRANSFER)||
                                     (TILED_MEM_MAP ? !tiled_transfer_valid :
                                      {8'b0,address}+{16'b0,length}>MEM_BYTES))))respond(8'd4,1);
                        else begin transfer_index<=0;state<=MREQ;end
                    end else respond(8'd5,1);
                end
                MREQ:if(mem_ready)begin
                    if(cmd==READ)state<=MWAIT;
                    else if(16'(transfer_index)+16'd1==length)respond(0,1);
                    else transfer_index<=transfer_index+9'd1;
                end
                MWAIT:if(mem_rvalid)state<=COMMIT_READ;
                COMMIT_READ:begin
                    if(16'(transfer_index)+16'd1==length)respond(0,length[6:0]+7'd1);
                    else begin transfer_index<=transfer_index+9'd1;state<=MREQ;end
                end
                RESPONSE:if(tx_ready)begin
                    if(tx_index>=2&&tx_index<10+response_length)tx_crc<=crc_byte(tx_crc,tx_data);
                    if(tx_index==11+response_length)state<=SYNC0;
                    else begin tx_index<=tx_index+7'd1;state<=TX_GAP;end
                end
                TX_GAP:state<=RESPONSE; // allows registered UART ready to fall
                default:state<=SYNC0;
            endcase
        end
    end
endmodule
