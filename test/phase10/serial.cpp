// Byte-level loopback for the real Python board client. No serial device.
#include "Vphase7_memory.h"
#include <cstdio>
#include <vector>
#include <stdexcept>

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vphase7_memory d;
    auto step = [&]() {
        d.clk=0; d.eval();
        int byte=d.tx_ready && d.tx_valid ? d.tx_data : -1;
        d.clk=1; d.eval();
        if (d.refresh_deadline_missed) throw std::runtime_error("late refresh");
        return byte;
    };
    d.rst_n=d.rx_valid=d.tx_ready=0;
    for (int i=0; i<4; ++i) step();
    d.rst_n=1;
    for (int i=0; i<4; ++i) step();
    // The pipe prefixes each request with its byte count. Responses
    // contain the unmodified UART frame, including negative replies.
    for (int lo; (lo=getchar())!=EOF;) {
        int hi=getchar();
        if (hi<0 || hi>1) return 1;
        d.rx_valid=1; d.tx_ready=0;
        for (int i=0; i<lo+256*hi; ++i) {
            int byte=getchar();
            if (byte==EOF) return 1;
            d.rx_data=byte; step();
        }
        d.rx_valid=0; d.tx_ready=1;
        std::vector<unsigned char> response;
        for (int i=0; i<100000; ++i) {
            int byte=step();
            if (byte>=0) response.push_back(byte);
            if (response.size()>=10 && response.size()==12u+response[8]+256u*response[9]) break;
        }
        if (response.size()<13 || response.size()!=12u+response[8]+256u*response[9]) return 1;
        fwrite(response.data(),1,response.size(),stdout);
        fflush(stdout);
        // Let device work advance between host polls.
        for (int i=0; i<64; ++i) step();
    }
    d.final();
}
