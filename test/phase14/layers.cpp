// Non-driving monitor. layers.py adds one call to observe() immediately
// before the active edge in a build-local copy of the ordinary bridge test.
static void observe();
#define main bridge_main
#include "observed_bridge.inc"
#undef main

#define E(signal) dut.rootp->phase7_uart_burst_bridge__DOT__core__DOT__engine__DOT__##signal
#define T(signal) dut.rootp->phase7_uart_burst_bridge__DOT__core__DOT__engine__DOT__tile__DOT__##signal
#define B(signal) dut.rootp->phase7_uart_burst_bridge__DOT__##signal

struct Tile {
    unsigned begin, pc, base, cycles, accepted, bank_retry, pipeline_wait, tag_wait;
    unsigned array_wait, output_wait, index, rgb_bytes;
    Bytes raw, writes, cfg;
};
static Tile tile;
static unsigned run_count;
static bool active;
static std::ofstream trace, data;

// One or two pixels share a group of four output channels. Both paths
// must place the final words in rows of four pixels.
static unsigned pixels_per_step() { return tile.cfg[5]>8 ? 1 : 2; }

static unsigned destination(unsigned offset) {
    unsigned w=offset/4;
    if (E(sparse_mode)) {
        unsigned groups=tile.cfg[5], quartet=w/(groups*4);
        unsigned width=pixels_per_step();
        unsigned pixel=(w/(groups*width)*width)%4+w%width;
        w=quartet*groups*4+4*(w/width%groups)+pixel;
    }
    return w*4;
}

static void check_dma() {
    const unsigned address=E(mem_addr);
    check(dut.dma_busy && E(mem_wr) && E(mem_wstrb)==255 && address%8==0,
          "invalid concurrent DMA beat");
    if (address>=0x8000) {
        check(address<0xaa00,"unsafe parameter prefetch");
        return;
    }
    // Only the two packed VWW strips may overlap a RUN. Validate the
    // command and the accepted beat, including on the launch edge.
    const unsigned base=tile.index==0 ? 0x1000 : 0x3100;
    const unsigned length=tile.index==0 ? 16704 : 12096;
    check((tile.index==0 || tile.index==4) && tile.cfg[0]==0 &&
          (tile.cfg[15]&128) && !E(sparse_mode) && B(seq_dma_to_sram) &&
          B(seq_dma_sram)==base && B(seq_dma_length)==length &&
          B(seq_dma_ext)==(tile.index==0 ? 0 : 16128) &&
          address>=base && address+8<=base+length,"unsafe RGB stream");
    tile.rgb_bytes+=8;
}

static void observe() {
    if (!busy_ticks) run_count=0;
    if (E(launch)) {
        check(!active && !E(busy) && busy(),"unexpected engine launch");
        active=true;
        tile=Tile{};
        tile.begin=busy_ticks;
        tile.index=run_count++;
        tile.pc=B(seq_index);
        tile.base=E(out_base)*16;
        for(unsigned i=0;i<16;i++) tile.cfg.push_back(E(cfg)[i/4]>>(8*(i%4)));
        tile.cfg.push_back(E(out_base));
        tile.cfg.push_back(E(out_base)>>8);
        tile.cfg.push_back(E(zp));
        tile.cfg.push_back(E(use_lut)+2*E(classifier)+128*E(sparse_mode));
        for (unsigned i=0;i<4;i++) tile.cfg.push_back(E(geometry)>>(8*i));
    }
    if ((E(launch) || E(busy)) && E(mem_req)) check_dma();
    if (E(busy)) {
        check(active,"engine outside RUN");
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
            unsigned idx=E(sparse_mode) ? (word_no%(pixels_per_step()*tile.cfg[5]))/4%4*4 : word_no%4*4;
            check(E(idx)==idx,"out-of-order output word");
            tile.raw.push_back(E(raw));
            tile.raw.push_back(E(raw)>>8);
            tile.raw.push_back(E(raw)>>16);
            tile.raw.push_back(E(raw)>>24);
        }
        check(T(mem_req)==E(emit_word),"missing or unexpected bank access");
        if (E(emit_word)) {
            unsigned offset=tile.base+destination(tile.writes.size());
            check(offset+4<=32768 && E(write_cursor)*4==offset &&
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
             <<",\"rgb_stream_bytes\":"<<tile.rgb_bytes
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
