// Non-driving monitor. layers.py adds one call to observe() immediately
// before the active edge in a build-local copy of the ordinary bridge test.
static void observe();
#define main bridge_main
#include "observed_bridge.inc"
#undef main

#define E(signal) dut.rootp->phase7_uart_burst_bridge__DOT__core__DOT__engine__DOT__##signal
#define T(signal) dut.rootp->phase7_uart_burst_bridge__DOT__core__DOT__engine__DOT__tile__DOT__##signal

struct Tile {
    unsigned begin, pc, base, cycles, accepted, bank_retry, pipeline_wait, tag_wait;
    unsigned array_wait, output_wait;
    Bytes raw, writes, cfg;
};
static Tile tile;
static bool active;
static std::ofstream trace, data;

// Two pixels per OC4 group. Restore the four-pixel physical row.
static unsigned destination(unsigned offset) {
    unsigned w=offset/4;
    if (E(sparse_mode)) {
        unsigned groups=tile.cfg[5], quartet=w/(groups*4);
        unsigned pair=w/(groups*2)%2, ch=w/2%groups;
        w=quartet*groups*4+4*ch+2*pair+w%2;
    }
    if (E(vertical_mode)) {
        unsigned p=((w/64)%8)*4+w%4;
        if (p<30) {
            unsigned i=p%10;
            unsigned q=(p/10)*10+(E(sparse_mode) ? (i/2+5*(i%2)) : (2*(i%5)+i/5));
            w=(w/512)*512+(q/4)*64+(w&60)+q%4;
        }
    }
    return w*4;
}

static void observe() {
    if (E(launch)) {
        check(!active && !E(busy) && busy(),"unexpected engine launch");
        active=true;
        tile=Tile{};
        tile.begin=busy_ticks;
        tile.pc=dut.rootp->phase7_uart_burst_bridge__DOT__seq_index;
        tile.base=E(out_base)*16;
        for(unsigned i=0;i<16;i++) tile.cfg.push_back(E(cfg)[i/4]>>(8*(i%4)));
        tile.cfg.push_back(E(out_base));
        tile.cfg.push_back(E(out_base)>>8);
        tile.cfg.push_back(E(zp));
        tile.cfg.push_back(E(use_lut)+2*E(classifier)+64*E(vertical_mode)+128*E(sparse_mode));
        for (unsigned i=0;i<4;i++) tile.cfg.push_back(E(geometry)>>(8*i));
    }
    if (E(busy)) {
        check(active,"engine outside RUN");
        if (E(mem_req)) {
            check(dut.dma_busy && E(mem_wr) && E(mem_addr)>=0x8000 &&
                  E(mem_addr)<0xaa00 && E(mem_wstrb)==255,"unsafe parameter prefetch");
        }
        tile.cycles++;
        if (E(sparse_mode)) {
            tile.accepted+=T(packed_valid) && T(array_ready);
        } else if (T(in_valid)) {
            if (T(in_ready)) tile.accepted++;
            else if (T(issue) && !T(final_read)) tile.bank_retry++;
            else if (!T(read_step)) tile.pipeline_wait++;
            else check(false,"unclassified input stall");
        }
        tile.array_wait+=T(packed_valid) && !T(array_ready);
        tile.output_wait+=T(out_valid) && !T(out_ready);
        if (E(pending)) {
            // Sparse rows expose the index of the accumulator row.
            unsigned word_no=tile.raw.size()/4;
            unsigned idx=E(sparse_mode) ? (word_no%(2*tile.cfg[5]))/4%4*4 : word_no%4*4;
            check(E(idx)==idx,"out-of-order output word");
            tile.raw.push_back(E(raw));
            tile.raw.push_back(E(raw)>>8);
            tile.raw.push_back(E(raw)>>16);
            tile.raw.push_back(E(raw)>>24);
        }
        check(T(mem_req)==E(emit_word),"missing or unexpected bank access");
        if (E(emit_word)) {
            unsigned offset=tile.base+destination(tile.writes.size());
            check(offset+4<=32768 && E(cursor)*4==tile.base+tile.writes.size() &&
                  T(mem_addr)*8==(offset&~7u) && T(mem_wr) &&
                  T(mem_wstrb)==((offset&4)?0xf0:0x0f),"wrong output address or byte enables");
            uint32_t word=T(mem_wdata)>>((offset&4)?32:0);
            check(word==uint32_t(E(value)),"bank write differs from result");
            for(unsigned j=0;j<4;j++) tile.writes.push_back(word>>(8*j));
        }
    }
    if (E(done)) {
        check(active && !E(busy) && E(elapsed)==tile.cycles &&
              tile.cycles+tile.begin+1==busy_ticks,"inconsistent RUN timing");
        active=false;
        for(auto bytes:{&tile.cfg,&tile.raw,&tile.writes})
            data.write(reinterpret_cast<const char*>(bytes->data()),bytes->size());
        trace<<"{\"pc\":"<<tile.pc<<",\"launch_cycle\":"<<tile.begin
             <<",\"engine_cycles\":"<<tile.cycles<<",\"accepted_beats\":"<<tile.accepted
             <<",\"bank_retry_cycles\":"<<tile.bank_retry<<",\"pipeline_wait_cycles\":"<<tile.pipeline_wait
             <<",\"tag_wait_cycles\":"<<tile.tag_wait<<",\"array_wait_cycles\":"<<tile.array_wait
             <<",\"output_wait_cycles\":"<<tile.output_wait<<",\"raw_bytes\":"<<tile.raw.size()
             <<",\"write_bytes\":"<<tile.writes.size()<<"}\n";
        check(bool(trace) && bool(data),"cannot save tile trace");
    }
}

int main(int argc,char** argv) {
    if(argc<5) return 1;
    std::string prefix=argv[3];
    trace.open(prefix+".tiles");
    data.open(prefix+".bin",std::ios::binary);
    int rc=bridge_main(argc,argv);
    trace.close();
    data.close();
    return rc || active || !trace || !data;
}
