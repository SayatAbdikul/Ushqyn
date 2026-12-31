// Scheduler for tile_replay.py. Counts real RTL stalls and checks every
// valid output. Addresses/parameters and the output sink are testbench logic.
#include "Vphase7_tile.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <array>
using Bytes = std::vector<uint8_t>;

static void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
static uint32_t word(const Bytes &data, size_t p) {
    return uint32_t(data.at(p)) | uint32_t(data.at(p+1))<<8 |
           uint32_t(data.at(p+2))<<16 | uint32_t(data.at(p+3))<<24;
}
static void edge(Vphase7_tile &d) {
    d.clk=1; d.eval(); d.clk=0; d.eval();
}
static void load(Vphase7_tile &d, const Bytes &b, bool weight) {
    check(b.size()%8==0 && b.size()<=(weight?16384:32768), "bank capacity");
    d.load_valid=1; d.load_weight=weight;
    for (size_t i=0;i<b.size();i+=8) {
        d.load_addr=i/8;
        d.load_data=word(b,i) | uint64_t(word(b,i+4))<<32;
        d.eval(); check(d.load_ready,"unexpected load stall");
        edge(d);
    }
    d.load_valid=0;
}

static void replay(Vphase7_tile &d, std::ifstream &stream) {
    int32_t h[22];
    stream.read(reinterpret_cast<char*>(h),sizeof(h));
    check(bool(stream),"truncated header");
    const auto [layer,dw,groups,ih,iw,oh,ow,kh,kw,sh,sw,pt,pl,oc,k,pad,bound,live,
                a_bytes,w_bytes,p_bytes,y_bytes] = h;
    auto next = [&](int n) {
        check(n>0 && n<=32768,"record length");
        Bytes data(n); stream.read(reinterpret_cast<char*>(data.data()),n);
        check(bool(stream),"truncated record"); return data;
    };
    auto x=next(a_bytes),w=next(w_bytes),p=next(p_bytes),y=next(y_bytes);
    check(oc*10==p_bytes && oh*ow*oc==y_bytes && oc>0 && k>0,"tile dimensions");
    check(!dw || kh*kw==k,"depthwise kernel");
    load(d,x,false);load(d,w,true);
    const int channels=(oc+3)/4, blocks=((oh*ow+3)/4)*channels;
    int issued=0, term=0, received=0, valid=0, cycles=0, stalls=0;
    d.in_depthwise=dw; d.in_pad=pad; d.out_ready=1;
    do {
        d.in_valid=issued<blocks;
        if (d.in_valid) {
            const int g=issued%channels, pix=(issued/channels)*4;
            d.in_w_addr=g*((k+1)&~1)+term;
            check(4*d.in_w_addr+4<=w_bytes,"weight address");
            d.in_offset=dw ? 0 : term%4;
            d.in_first=term==0; d.in_last=term+(dw?1:LANES)>=k;
            d.in_a_addr=0; d.in_mask=0; d.in_zp=0; d.in_shift=0;
            for (int i=0;i<4;i++) {
                int row=(pix+i)/ow*sh - pt, col=(pix+i)%ow*sw - pl;
                if (dw) {row+=term/kw; col+=term%kw;}
                if (pix+i<oh*ow && row>=0 && row<ih && col>=0 && col<iw) {
                    int pos=row*iw+col;
                    int address=((pos/4)*groups + (dw?g:term/4))*4 + pos%4;
                    check(address>=0 && 4*address+4<=a_bytes,"activation address");
                    d.in_mask |= 1<<i;
                    d.in_a_addr |= uint64_t(address) << (13*i);
                }
                int param=(4*g+i)*10;
                if (param<p_bytes) {
                    d.in_bias[i]=word(p,param); d.in_multiplier[i]=word(p,param+4);
                    d.in_shift|=uint32_t(p[param+8])<<(6*i);
                    d.in_zp|=uint32_t(p[param+9])<<(8*i);
                } else {
                    d.in_bias[i]=0; d.in_multiplier[i]=0;
                }
            }
        }
        d.eval();
        if (d.in_valid && d.in_ready) {
            if (d.in_last) {issued++; term=0;} else term+=dw?1:LANES;
        } else if (d.in_valid) stalls++;
        if (d.out_valid) {
            check(received<blocks*16 && d.out_index==received%16,"ordering");
            const int b=received/16, pixel=b/channels*4+received%16/4;
            const int c=b%channels*4+received%4;
            if (pixel<oh*ow && c<oc) {
                if (d.out_value!=y[pixel*oc+c]) {
                    std::cerr<<"layer "<<layer<<" pixel "<<pixel<<" channel "<<c
                             <<" expected "<<int(int8_t(y[pixel*oc+c]))
                             <<" got "<<int(int8_t(d.out_value))<<"\n";
                    throw std::runtime_error("value mismatch");
                }
                ++valid;
            }
            ++received;
        }
        edge(d); check(++cycles<5000000,"hang");
    } while (issued!=blocks || d.busy || received<blocks*16);
    check(valid==y_bytes,"output count");
    std::cout<<"{\"layer\":"<<layer<<",\"loads\":"<<(a_bytes+w_bytes)/8
             <<",\"cycles\":"<<cycles<<",\"blocks\":"<<blocks<<",\"outputs\":"<<valid
             <<",\"stalls\":"<<stalls<<"}"<<std::endl;
}
int main(int argc,char **argv) try {
    Verilated::commandArgs(argc,argv);
    check(argc==2,"provide replay file");
    std::ifstream stream(argv[1],std::ios::binary);
    check(bool(stream),"open replay");
    Vphase7_tile d;
    d.mem_req=0;d.mem_wr=0;d.mem_wdata=0;d.mem_addr=0;d.mem_wstrb=0;
    d.clk=0;d.rst_n=0;d.in_valid=0;d.load_valid=0;d.flush=0;
    edge(d);d.rst_n=1;edge(d);
    while (stream.peek()!=EOF) replay(d,stream);
    d.final();return 0;
} catch (std::exception &e) {
    std::cerr<<e.what()<<"\n";return 1;
}
