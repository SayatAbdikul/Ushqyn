// UART client and run checks come from bridge.cpp via run_memory.py.
// Test the full burst adapter and refresh logic without a synthetic RAM delay.
#include "Vphase7_memory.h"
#include "verilated.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;
static Vphase7_memory dut;
static unsigned seq, final_beat, drains_seen, busy_ticks, score_at_write, drain;
static bool running, remaining;
static unsigned mark_tick, score_address, last_score_write;
static Bytes expected_scores;
static bool busy() { return dut.seq_busy; }
static int step();
#include "bridge_uart.inc"

// Probe the controller's committed words independently of the port's read cache.
static struct {
    unsigned size() const { return 8u << 20; }
    uint8_t operator[](unsigned address) const {
        dut.probe_word=address>>2;
        dut.eval();
        return uint8_t(dut.probe_data>>((address&3)*8));
    }
} memory;

static struct {
    unsigned refresh, reads, writes, read_beats, write_beats, write_bytes;
    unsigned blocked, last_accept, queued, responses;
} stats;

static int step() {
    dut.clk=0;
    dut.eval();
    int out=dut.tx_valid && dut.tx_ready ? dut.tx_data : -1;
    if (busy()) {
        ++busy_ticks;
        stats.queued+=dut.queued;
        stats.responses+=dut.ext_rvalid;
        check(stats.responses<=stats.read_beats,"unrequested response");
        if (dut.cmd_en) {
            if (dut.cmd==1) ++stats.refresh;
            if (dut.cmd==5) ++stats.reads;
            if (dut.cmd==4) ++stats.writes;
        }
        if (dut.ext_req && !dut.ext_ready) ++stats.blocked;
        if (dut.ext_req && dut.ext_ready) {
            if (dut.ext_wr) {
                ++stats.write_beats;
                if (!dut.score_cycles) last_score_write=dut.ext_addr;
                stats.write_bytes+=__builtin_popcount(dut.ext_wstrb);
            } else ++stats.read_beats;
        }
    }
    if (remaining) {
        check(busy() && dut.score_cycles==score_at_write,"invalid status during final write");
        ++drain;
    }
    if (running && dut.score_cycles && dut.ext_req && dut.ext_ready &&
        dut.ext_wr && dut.ext_addr==final_beat) {
        ++drains_seen;
        score_at_write=dut.score_cycles;
        stats.last_accept=busy_ticks;
        remaining=true;
    }
    dut.clk=1;
    dut.eval();
    if (running && dut.score_cycles) {
        if (!mark_tick) {
            mark_tick=busy_ticks;
            check(!dut.write_dirty && last_score_write==((score_address+expected_scores.size()-1)&~7u),
                  "score mark before score write drain");
            for(size_t i=0;i<expected_scores.size();++i)
                check(memory[score_address+i]==expected_scores[i],"uncommitted score at checkpoint");
        }
        check(dut.score_cycles==mark_tick,"score checkpoint differs from observed edge");
    }
    if (dut.refresh_deadline_missed) throw std::runtime_error("refresh deadline missed");
    if (remaining) {
        remaining=dut.write_dirty;
        if (remaining && !busy()) throw std::runtime_error("retired with a buffered write");
    }
    return out;
}

static void run(const std::string& dir, std::ostream& output) {
    stats={};
    drain=0;
    mark_tick=0;
    last_score_write=~0u;
    std::ifstream locations(dir+"/checks.txt");
    std::string scores;
    check(bool(locations>>score_address>>scores),"missing score address");
    expected_scores=file(dir+"/"+scores);
    // Upload, launch, verify counters and compare all requested tensors.
    #include "bridge_run.inc"
    check(stats.refresh && stats.reads && stats.writes && stats.queued && stats.responses==stats.read_beats,"missing SDRAM activity");
    check(drain && stats.last_accept+drain<=elapsed,"incorrect final write timing");
    output<<"{\"score_cycles\":"<<mark<<",\"elapsed_cycles\":"<<elapsed
          <<",\"engine_cycles\":"<<engine<<",\"dma_cycles\":"<<dma
          <<",\"overlap_cycles\":"<<overlap<<",\"tensor_checks\":"<<count
          <<",\"final_write_accept_cycle\":"<<stats.last_accept
          <<",\"final_write_hold_cycles\":"<<drain
          <<",\"refresh_commands\":"<<stats.refresh
          <<",\"read_bursts\":"<<stats.reads<<",\"write_bursts\":"<<stats.writes
          <<",\"read_beats\":"<<stats.read_beats<<",\"write_beats\":"<<stats.write_beats
          <<",\"strobed_write_bytes\":"<<stats.write_bytes
          <<",\"queued_cycles\":"<<stats.queued
          <<",\"read_responses\":"<<stats.responses
          <<",\"blocked_request_cycles\":"<<stats.blocked<<"}"<<std::endl;
    std::cout<<dir<<" score="<<mark<<" total="<<elapsed<<" refresh="<<stats.refresh
             <<" drain="<<drain<<" checks="<<count<<std::endl;
}

int main(int argc, char** argv) try {
    Verilated::commandArgs(argc,argv);
    check(argc>=3,"usage: memory OUTPUT FIXTURE...");
    std::ofstream output(argv[1]);
    check(bool(output),"cannot open output");
    dut.rst_n=0;dut.rx_valid=0;dut.tx_ready=0;
    for (int i=0;i<4;i++) step();
    dut.rst_n=1;
    for (int i=0;i<4;i++) step();
    check(dut.init_done,"SDRAM model failed to initialize");
    check(command(8)==Bytes({'B','W',0,1}),"burst capability");
    for (int i=2;i<argc;i++) run(argv[i],output);
    dut.final();
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
