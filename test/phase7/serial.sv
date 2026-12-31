// 8N1 loopback. Check bit lengths independently of the receiver's divisor.
module phase7_serial_check #(parameter integer HZ=40500000, TICKS=54)
    (input wire clk, rst_n, output logic done);
    logic [7:0] tx=0;
    logic valid=0;
    wire [7:0] rx;
    wire ready,line,received;
    uart_tx #(.CLK_FREQ(HZ),.BAUD_RATE(750000)) transmitter(
        .clk(clk),.rst_n(rst_n),.tx_data(tx),.tx_valid(valid),.tx_ready(ready),.tx_o(line));
    uart_rx #(.CLK_FREQ(HZ),.BAUD_RATE(750000)) receiver(
        .clk(clk),.rst_n(rst_n),.rx_i(line),.rx_data(rx),.rx_valid(received));

    integer count=0;
    always @(negedge clk) if(rst_n && received) begin
        if(count>=256 || rx!==count[7:0]) $fatal(1,"receive error %d %d",HZ,count);
        count=count+1;
    end
    initial begin
        done=0;
        wait(rst_n);
        for(integer n=0;n<256;n=n+1) begin
            @(negedge clk);
            while(!ready) @(negedge clk);
            tx=n[7:0]; valid=1;
            @(negedge clk); valid=0;
            @(negedge clk);
            for(integer bit_index=0;bit_index<10;bit_index=bit_index+1) begin
                repeat(TICKS) begin
                    if (line!==(bit_index==0 ? 1'b0 : bit_index==9 ? 1'b1 : tx[bit_index-1]))
                        $fatal(1,"serial bit mismatch %d %d %d",HZ,n,bit_index);
                    @(negedge clk);
                end
            end
        end
        repeat(TICKS) @(negedge clk);
        if(count!=256) $fatal(1,"lost UART frame");
        done=1;
    end
endmodule

module phase7_serial;
    logic clk=0, rst_n=0;
    wire a,b;
    always #1 clk=~clk;
    phase7_serial_check #(27000000,36) slow(clk,rst_n,a);
    phase7_serial_check #(40500000,54) fast(clk,rst_n,b);
    initial begin
        repeat(5) @(negedge clk);
        rst_n=1;
        wait(a && b);
        $display("PASS 256 bytes per clock, 750000 baud, 36/54 cycles per bit");
        $finish;
    end
    initial #400000 $fatal(1,"UART timeout");
endmodule
