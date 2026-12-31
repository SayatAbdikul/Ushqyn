// Verilator model of the actual UART burst bridge with an abstract RAM port.
// All loads, launches and counter reads pass through the byte-frame parser.
// Keep the same DUT across fixtures to exercise program and table changes.
#include "Vphase7_uart_burst_bridge.h"
#include "Vphase7_uart_burst_bridge___024root.h"
#include "verilated.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<uint8_t>;
static Vphase7_uart_burst_bridge dut;
static Bytes memory(8*1024*1024);
static std::mt19937 rng;
struct Beat { unsigned address; uint64_t data; unsigned write, mask; };
static Beat blocked, deferred;
static bool stalls, pending, held, running;
static unsigned read_delay, seq, drain, remaining, final_beat, drains_seen;
static unsigned busy_ticks, score_at_write;
static uint64_t pending_data;

static void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
static Bytes file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    check(bool(f), "missing " + path);
    return Bytes(std::istreambuf_iterator<char>(f), {});
}
static uint32_t le32(const Bytes& b, unsigned offset) {
    uint32_t value=0;
    for (unsigned i=0;i<4;i++) value|=uint32_t(b.at(offset+i))<<(8*i);
    return value;
}
static uint16_t crc(const Bytes& b, unsigned end) {
    uint16_t c=65535;
    for(unsigned i=2;i<end;i++){
        c^=uint16_t(b[i])<<8;
        for(int j=0;j<8;j++) c=c&0x8000 ? (c<<1)^0x1021 : c<<1;
    }
    return c;
}
static void commit(const Beat& b) {
    for(unsigned i=0;i<8;i++)
        if ((b.mask>>i)&1) memory.at(b.address+i)=b.data>>(8*i);
}
static bool busy() { return dut.rootp->phase7_uart_burst_bridge__DOT__seq_busy; }
static unsigned score() { return dut.rootp->phase7_uart_burst_bridge__DOT__score_cycles; }
static int step() {
    dut.clk=0;
    if (busy()) busy_ticks++;
    dut.memory_port_busy=remaining!=0;
    dut.ext_ready=!pending && !remaining && (!stalls || rng()%5!=0);
    dut.ext_rvalid=0;
    if(pending){
        if (!read_delay) { dut.ext_rvalid=1; dut.ext_rdata=pending_data; pending=false; }
        else read_delay--;
    }
    dut.eval();
    int out=dut.tx_valid && dut.tx_ready ? dut.tx_data : -1;
    Beat b{dut.ext_addr,dut.ext_wdata,dut.ext_wr,dut.ext_wstrb};
    if(held) check(dut.ext_req && b.address==blocked.address && b.data==blocked.data &&
                   b.write==blocked.write && b.mask==blocked.mask,"request changed while stalled");
    held=dut.ext_req && !dut.ext_ready;
    if (held) blocked=b;
    if (remaining){
        check(busy() && score()==score_at_write,"retirement or score change during buffered write");
        if (--remaining==0) commit(deferred);
    }
    if (dut.ext_req && dut.ext_ready) {
        check(!(b.address%8) && b.address+8<=memory.size(),"RAM alignment or range");
        if (b.write){
            if (running && score() && b.address==final_beat){
                drains_seen++;
                score_at_write=score();
                deferred=b;
                remaining=drain;
            }
            if(!remaining) commit(b);
        } else {
            pending=true;read_delay=stalls ? rng()%5 : 0;pending_data=0;
            for(unsigned i=0;i<8;i++) pending_data|=uint64_t(memory[b.address+i])<<(8*i);
        }
    }
    dut.clk=1;dut.eval();
    if (dut.memory_port_busy) check(busy(),"sequencer stopped while final beat pending");
    return out;
}
static Bytes command(unsigned op, unsigned addr=0, const Bytes& data={}, unsigned n=0) {
    if (op==3 || op==9) n=data.size();
    Bytes req={0xa5,0x5a,2,uint8_t(op),uint8_t(seq++),uint8_t(addr),uint8_t(addr>>8),
               uint8_t(addr>>16),uint8_t(n),uint8_t(n>>8)};
    req.insert(req.end(),data.begin(),data.end());
    auto c=crc(req,req.size());req.push_back(c);req.push_back(c>>8);
    dut.tx_ready=0;dut.rx_valid=1;
    for(auto x:req){dut.rx_data=x;step();}
    dut.rx_valid=0;dut.tx_ready=1;
    Bytes reply;
    size_t total=0;
    for(unsigned i=0;i<100000;i++){
        int x=step();
        if(x>=0) reply.push_back(x);
        if(reply.size()==10) total=12+reply[8]+(unsigned(reply[9])<<8);
        if(total && reply.size()==total) break;
    }
    check(total>=13 && reply.size()==total,"UART timeout");
    check(reply[0]==0xa5 && reply[1]==0x5a && reply[2]==2 &&
          reply[3]==(op|128) && reply[4]==req[4],"UART header");
    check(crc(reply,total-2)==(reply[total-2]|(unsigned(reply[total-1])<<8)),"UART CRC");
    check(reply[10]==0,"UART rejection "+std::to_string(reply[10]));
    return Bytes(reply.begin()+11,reply.end()-2);
}
static void upload(unsigned op, unsigned base, const Bytes& bytes) {
    const unsigned chunk=op==9 ? 256 : 64;
    for(unsigned i=0;i<bytes.size();i+=chunk){
        auto part=Bytes(bytes.begin()+i,bytes.begin()+std::min<size_t>(i+chunk,bytes.size()));
        command(op,base+i,part);
    }
}
static unsigned read_score() {
    auto regs=command(2,0x410020,{},8);
    check(regs.size()==8 && le32(regs,0)==0x31584d53,"missing SMX1");
    return le32(regs,4);
}
static void run(const std::string& dir, unsigned seed, std::ostream& output) {
    auto payload=file(dir+"/payload.bin"), input=file(dir+"/input.bin"), program=file(dir+"/commands.bin");
    auto n=program.size();
    check(n>=96 && n<=32768 && n%16==0 && le32(program,n-48)==1,"invalid program tail");
    auto prob=le32(program,n-44), classes=le32(program,n-36);
    check((classes==2 || classes==12) && prob+classes<=memory.size(),"invalid probability target");
    final_beat=(prob+classes-1)&~7u;
    stalls=false;
    command(7);
    check(read_score()==0,"stale score timestamp after RESET");
    command(3,0x41001c,{0,0});
    upload(9,0x800000,payload);
    upload(9,0x800000,input);
    upload(3,0x500000,program);
    rng.seed(seed);stalls=seed!=0;
    running=true;drains_seen=0;busy_ticks=0;
    command(3,0x410000,{1});
    while(busy() && busy_ticks<200000000) step();
    check(!busy() && !remaining && drains_seen==1,"timeout or missing settled output");
    running=false;
    auto regs=command(2,0x410000,{},32);
    check(regs.size()==32 && !regs[0] && !regs[1] && le32(regs,4)==0x34514553,"SEQ4 status");
    auto elapsed=le32(regs,8), engine=le32(regs,12), dma=le32(regs,16), overlap=le32(regs,20);
    auto mark=read_score();
    check(elapsed==busy_ticks && le32(regs,24)==n/16-1,"incorrect timer or HALT index");
    check(engine+dma-overlap<=elapsed && overlap<=std::min(engine,dma),"cycle decomposition");
    check(mark && mark==score_at_write && elapsed>mark+drain,"bad checkpoint timing");
    std::ifstream checks(dir+"/checks.txt");
    unsigned addr,count=0;
    std::string name;
    while(checks>>addr>>name){
        auto expected=file(dir+"/"+name);
        check(addr+expected.size()<=memory.size(),"check range");
        if(expected.size()<=64){
            auto data=command(2,0x800000+addr,{},expected.size());
            check(data==expected,"UART readback mismatch "+name);
        }
        for(size_t i=0;i<expected.size();i++)
            check(memory[addr+i]==expected[i],"tensor mismatch "+name+" offset "+std::to_string(i));
        count++;
    }
    check(count>=2,"incomplete tensor checks");
    output<<"{\"score_cycles\":"<<mark<<",\"elapsed_cycles\":"<<elapsed
          <<",\"engine_cycles\":"<<engine<<",\"dma_cycles\":"<<dma
          <<",\"overlap_cycles\":"<<overlap<<",\"tensor_checks\":"<<count
          <<",\"final_write_hold_cycles\":"<<drain<<"}\n";
    std::cout<<dir<<" seed="<<seed<<" score="<<mark<<" total="<<elapsed
             <<" drain="<<drain<<" checks="<<count<<std::endl;
}
int main(int argc, char** argv) try {
    Verilated::commandArgs(argc,argv);
    check(argc>=5,"usage: bridge SEED HOLD OUTPUT FIXTURE...");
    unsigned seed=std::stoul(argv[1]);drain=std::stoul(argv[2]);
    std::ofstream output(argv[3]);
    check(bool(output),"cannot open output");
    dut.rst_n=0;dut.rx_valid=0;dut.tx_ready=0;dut.memory_initialized=1;
    for(int i=0;i<4;i++)step();
    dut.rst_n=1;for(int i=0;i<4;i++)step();
    check(command(8)==Bytes({'B','W',0,1}),"burst capability");
    for(int i=4;i<argc;i++) run(argv[i],seed,output);
    dut.final();
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
