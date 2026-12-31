// Reuse the same UART parser, external RAM model and end-to-end fixture
// checks as the regular bridge test. Only one physical reset per process.
#define main ordinary_bridge_main
#include "bridge.cpp"
#undef main

static constexpr unsigned ext=0x200, scratch=0x100;
static const Bytes local_guard{1,2,3,4,5,6,7,8};
static const Bytes remote_guard{90,91,92,93,94,95,96,97};

static void status(bool active, unsigned error) {
    auto s=command(5);
    check(s.size()==38 && s[0]==active && s[1]==error && le32(s,34)==0,
          "unexpected UART STATUS, busy="+std::to_string(s.at(0))+
          " error="+std::to_string(s.at(1)));
}

static void instruction(Bytes& code, unsigned op, unsigned a=0, unsigned b=0, unsigned c=0) {
    for(auto word:{op,a,b,c})
        for(int i=0;i<4;i++) code.push_back(word>>(8*i));
}

// Keep ready low until the parser delivers ABORT. A blocked request may
// withdraw on abort, unlike an accepted read which must drain its response.
static unsigned abort_blocked_write() {
    Bytes frame{0xa5,0x5a,2,6,uint8_t(seq++),0,0,0,0,0};
    auto c=crc(frame,frame.size());
    frame.push_back(c); frame.push_back(c>>8);
    dut.tx_ready=0;
    unsigned held_cycles=0;
    for(unsigned i=0;i<96;i++) {
        dut.rx_valid=i>=64 && i<64+frame.size();
        if(dut.rx_valid) dut.rx_data=frame[i-64];
        dut.clk=0; dut.ext_ready=0; dut.ext_rvalid=0; dut.eval();
        if(!dut.ext_req) {
            check(i>=64+frame.size(),"write withdrawn before abort");
            break;
        }
        check(dut.ext_wr && dut.ext_addr==ext && dut.ext_wstrb==0xff &&
              dut.ext_wdata==0x0807060504030201ULL && dut.dma_busy && busy() && score(),
              "unstable blocked DMA write");
        held_cycles++;
        dut.clk=1; dut.eval();
    }
    check(!dut.ext_req,"ABORT did not withdraw blocked write");
    dut.rx_valid=0; dut.tx_ready=1;
    Bytes reply;
    for(int i=0;i<100 && reply.size()<13;i++) {
        int x=step();
        if(x>=0) reply.push_back(x);
        check(!dut.ext_req,"write reappeared after abort");
    }
    check(reply.size()==13 && reply[0]==0xa5 && reply[1]==0x5a &&
          reply[2]==2 && reply[3]==0x86 && reply[4]==frame[4] &&
          reply[8]==1 && !reply[9] && !reply[10] &&
          crc(reply,11)==(reply[11]|(unsigned(reply[12])<<8)),"ABORT acknowledgement");
    return held_cycles;
}

static void exercise(bool bad_op, bool write, std::ostream& results) {
    const char* name=bad_op ? "bad_opcode_read" : write ? "abort_write" : "abort_read";
    stalls=false;
    command(7);
    status(false,0);
    command(3,scratch,local_guard);
    command(9,0x800000+ext,remote_guard);
    Bytes code;
    // Leave time for the complete launch reply before injecting backpressure.
    for(int i=0;i<8;i++) instruction(code,3);
    instruction(code,4);
    instruction(code,write ? 1 : 257,ext,scratch,8);
    instruction(code,bad_op ? 255 : 515);
    instruction(code,0);
    upload(3,0x500000,code);
    command(3,0x410000,{1});
    for(int i=0;i<128 && !dut.ext_req;i++) step();
    check(busy() && dut.dma_busy && score() && dut.ext_req && dut.ext_wr==write &&
          dut.ext_addr==ext && !pending && !held,"missing DMA request or checkpoint");
    unsigned checkpoint=score(), held_cycles;
    if(write) {
        held_cycles=abort_blocked_write();
    } else {
        step();
        check(pending && !dut.ext_req,"expected an accepted DMA read");
        read_delay=10000;
        if(!bad_op) {
            status(true,0);
            command(6);
        }
        status(true,bad_op ? 10 : 6);
        bool rejected=false;
        try { command(3,0x410000,{1}); }
        catch(const std::runtime_error& e) {
            rejected=std::string(e.what())=="UART rejection 3";
        }
        check(rejected,"restart was not rejected while draining");
        for(int i=0;i<64;i++) {
            step();
            check(pending && !dut.ext_req && dut.dma_busy && busy() && !score(),
                  "early retirement or stale checkpoint before late response");
        }
        held_cycles=10000-read_delay;
        read_delay=0;
        step();
        check(!pending,"late read response not delivered");
    }
    for(int i=0;i<32 && busy();i++) step();
    check(!busy() && !dut.dma_busy && !score(),"failed to drain aborted transfer");
    unsigned error=bad_op ? 10 : 6;
    status(false,error);
    auto regs=command(2,0x410000,{},32);
    check(!regs.at(0) && regs.at(1)==error && le32(regs,4)==0x34514553 &&
          le32(regs,8)>checkpoint && read_score()==0,"SEQ4 fault record");
    check(command(2,scratch,{},8)==local_guard &&
          command(2,0x800000+ext,{},8)==remote_guard,"aborted transfer changed data");

    // RESET clears SEQ4, but fast_dma retains error 2 until another DMA starts.
    command(7);
    auto cleared=command(2,0x410000,{},8);
    check(!cleared.at(0) && !cleared.at(1) && !read_score(),"RESET did not clear SEQ4");
    status(false,2);
    Bytes good;
    instruction(good,257,ext,scratch,8);
    instruction(good,0);
    upload(3,0x500000,good);
    command(3,0x410000,{1});
    for(int i=0;i<32 && busy();i++) step();
    status(false,0);
    check(command(2,scratch,{},8)==remote_guard,"fresh DMA did not copy cleanly");
    results<<"{\"fault\":\""<<name<<"\",\"hold_cycles\":"<<held_cycles
           <<",\"sequence_error\":"<<error<<",\"score_before_fault\":"<<checkpoint
           <<",\"score_after_fault\":0,\"status_after_reset\":2,\"status_after_dma\":0}\n";
    std::cout<<name<<" hold="<<held_cycles<<" error="<<error<<" recovered"<<std::endl;
}

int main(int argc,char** argv) try {
    Verilated::commandArgs(argc,argv);
    check(argc==4,"usage: recovery FIXTURE FAULTS RERUNS");
    std::ofstream faults(argv[2]),reruns(argv[3]);
    check(bool(faults) && bool(reruns),"cannot open reports");
    dut.rst_n=0; dut.memory_initialized=1; dut.rx_valid=0; dut.tx_ready=0;
    for(int i=0;i<4;i++) step();
    dut.rst_n=1;
    for(int i=0;i<4;i++) step();
    check(command(8)==Bytes({'B','W',0,1}),"burst capability");
    drain=41;
    run(argv[1],6063,reruns);
    for(int i=0;i<3;i++) {
        exercise(i==0,i==2,faults);
        run(argv[1],6063,reruns);
        status(false,0);
    }
    dut.final();
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
