// Exercise abort on an accepted shadow-page read, then use the same device
// for the regular fixed or stalled bridge suite, without a hardware reset.
#define main ordinary_bridge_main
#include "../phase7/bridge.cpp"
#undef main

static void abort_prefetch(const std::string& dir, unsigned tile, unsigned beat) {
    stalls=false;
    command(7);
    upload(9,0x800000,file(dir+"/payload.bin"));
    upload(9,0x800000,file(dir+"/input.bin"));
    upload(3,0x500000,file(dir+"/commands.bin"));
    command(3,0x410000,{1});
    unsigned launches=0, seen=0;
    for(unsigned i=0;i<500000 && busy();i++) {
        bool active=dut.engine_busy;
        step();
        if(!active && dut.engine_busy) ++launches;
        if(launches==tile && dut.engine_busy && dut.dma_busy && pending && ++seen==beat) break;
    }
    check(seen==beat && pending && !held && !score(),"missing overlapped DMA read");
    read_delay=10000;
    command(6);
    for(unsigned i=0;i<64;i++) {
        step();
        check(pending && busy() && dut.dma_busy && !dut.engine_busy && !dut.ext_req && !score(),
              "failed to flush compute or drain prefetch");
    }
    read_delay=0;
    for(unsigned i=0;i<32 && busy();i++) step();
    check(!busy() && !pending && !dut.dma_busy && !score(),"late response did not retire");
    auto regs=command(2,0x410000,{},32);
    check(regs.at(1)==6 && le32(regs,20)>0,"missing overlapped abort record");
}

int main(int argc, char** argv) try {
    Verilated::commandArgs(argc,argv);
    check(argc>=5,"usage: prefetch SEED HOLD OUTPUT FIXTURE...");
    unsigned seed=std::stoul(argv[1]);
    drain=std::stoul(argv[2]);
    std::ofstream output(argv[3]);
    check(bool(output),"cannot open output");
    dut.rst_n=0; dut.rx_valid=0; dut.tx_ready=0; dut.memory_initialized=1;
    for(int i=0;i<4;i++) step();
    dut.rst_n=1;
    for(int i=0;i<4;i++) step();
    check(command(8)==Bytes({'B','W',0,1}),"burst capability");
    // First read on one page, partially populated opposite page in the other run.
    abort_prefetch(argv[4],seed ? 2 : 1,seed ? 37 : 1);
    for(int i=4;i<argc;i++) run(argv[i],seed,output);
    dut.final();
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
