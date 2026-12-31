// Functional checks for 48 KiB of physical operands, conflict replay,
// parameter ownership, array arithmetic and the signed output pipeline.
#include "Vphase7_tile.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <random>
#include <stdexcept>

static constexpr int K = PHASE7_K;
static constexpr int WEIGHT_WORDS = PHASE7_DEPTH;

static void check(bool valid, const char *msg) {
    if (!valid) throw std::runtime_error(msg);
}

static int byte_at(uint32_t word, int n) {
    return int8_t(word >> (n*8));
}

struct Tile {
    Vphase7_tile d;
    std::mt19937 rng{76423};
    std::array<uint32_t,8192> a{};
    std::array<uint32_t,2*WEIGHT_WORDS> w{};
    std::deque<int> expected;
    std::array<int,16> sums{};
    int next = 0, ticks = 0, outputs = 0, stalls = 0;
    bool held = false;

    void reference() {
        if (d.in_first) sums.fill(0);
        for (int i=0; i<16; i++) {
            int p = i/4, c = i%4;
            uint32_t pixel = a[(d.in_a_addr >> (13*p)) & 8191];
            for (int t=0; t<(d.in_depthwise ? 1 : K); t++) {
                int x = ((d.in_mask >> p)&1) ? byte_at(pixel, d.in_depthwise ? c : d.in_offset+t)
                                                : int8_t(d.in_pad);
                sums[i] += x*byte_at(w[d.in_w_addr+t], c);
            }
            if (!d.in_last) continue;
            int64_t raw = int64_t(sums[i]) + int32_t(d.in_bias[c]);
            int64_t product = raw * d.in_multiplier[c];
            int shift = (d.in_shift >> (6*c)) & 63;
            int64_t mag = product < 0 ? -product : product;
            int64_t result = (mag + (1LL << (shift-1))) >> shift;
            result = (product < 0 ? -result : result) + byte_at(d.in_zp,c);
            expected.push_back(std::max<int64_t>(-128,std::min<int64_t>(127,result)));
        }
    }

    bool tick() {
        check(++ticks < 300000, "banked tile timeout");
        d.clk = 0;
        d.eval();
        bool accepted = d.in_valid && d.in_ready;
        if (!d.rst_n || d.flush) {
            check(!d.out_valid && !accepted && !d.load_ready && !d.busy, "flush leak");
            expected.clear();
            held = false;
            next = 0;
        } else {
            check(!held || d.out_valid, "lost stalled byte");
            check(!d.busy || !d.load_ready, "store open during execution");
            if (d.load_valid) check(d.load_ready && !accepted, "bad load handshake");
            held = d.out_valid && !d.out_ready;
            if (held) stalls++;
            if (d.out_valid) {
                check(!expected.empty(), "extra output");
                check(d.out_index == next && int8_t(d.out_value) == expected.front(),
                      "wrong output or index");
                if (d.out_ready) {
                    next = (next+1)%16;
                    expected.pop_front();
                    outputs++;
                }
            }
            if (accepted) reference();
        }
        d.clk = 1;
        d.eval();
        return accepted;
    }

    void drain() {
        d.in_valid = 0;
        d.out_ready = 1;
        while (!expected.empty()) tick();
        check(!d.busy, "tile failed to drain");
    }

    void load() {
        d.mem_req = d.mem_wr = d.mem_addr = d.mem_wdata = d.mem_wstrb = 0;
        d.rst_n = 0;
        tick();
        d.rst_n = 1;
        d.load_valid = 1;
        d.in_valid = 0;
        for (int kind=0; kind<2; kind++) {
            d.load_weight = kind;
            int size = kind ? w.size() : a.size();
            auto data = kind ? w.data() : a.data();
            for (int i=0; i<size; i+=2) {
                data[i] = rng();
                data[i+1] = kind && i == size-2 ? 0 : rng();
                d.load_addr = i/2;
                d.load_data = (uint64_t(data[i+1])<<32) | data[i];
                tick();
            }
        }
        d.load_valid = 0;
    }

    void store(int address, uint8_t mask) {
        d.mem_req = d.mem_wr = 1;
        d.mem_addr = address;
        d.mem_wstrb = mask;
        uint64_t high = rng();
        d.mem_wdata = (high << 32) | rng();
        for (int j=0; j<8; j++) if ((mask>>j)&1) {
            auto &word = a[2*address+j/4];
            int shift = (j%4)*8;
            word = (word & ~(255u << shift)) |
                   (uint32_t((d.mem_wdata >> (8*j)) & 255u) << shift);
        }
    }

    void read_all() {
        d.mem_req = 1;
        d.mem_wr = 0;
        for (int i=0; i<4096; i++) {
            d.mem_addr = i;
            tick();
            check(d.mem_rdata == (uint64_t(a[2*i+1])<<32 | a[2*i]), "bad activation read");
        }
        d.mem_req = 0;
    }

    // For directed patterns, conflict is the number of pixels mapped to
    // bank 0. Other pixels use separate banks. A zero selects random banks.
    void prepare(int conflict, bool dw, int k, int n) {
        d.in_valid = 1;
        d.in_first = k == 0;
        d.in_last = k+1 == n;
        d.in_depthwise = dw;
        d.in_w_addr = rng()%w.size();
        d.in_offset = rng()%4;
        if (!dw && K == 2) {
            d.in_w_addr &= ~1;
            d.in_offset &= ~1;
            if (d.in_last && n%2) d.in_w_addr = w.size()-2; // odd K with zero second weight
        }
        d.in_mask = conflict ? 15 : rng()%16;
        d.in_pad = rng();
        d.in_a_addr = 0;
        d.in_shift = 0;
        d.in_zp = rng();
        for (int i=0; i<4; i++) {
            int bank = conflict ? (i<conflict ? 0 : i) : rng()%4;
            d.in_a_addr |= uint64_t(4*(rng()%2048)+bank) << (13*i);
            d.in_multiplier[i] = 1 + rng()%1023;
            d.in_shift |= (16+rng()%8) << (6*i);
            d.in_bias[i] = int(rng()%40001)-20000;
        }
    }

    int benchmark(int n, int conflict, bool dw) {
        int start = ticks;
        for (int block=0; block<64; block++) {
            for (int k=0; k<n; k++) {
                prepare(conflict,dw,k,n);
                while (!tick()) {}
            }
        }
        drain();
        return ticks-start;
    }
};

int main() {
    Tile t;
    t.load();
    t.read_all();
    for (int i=0; i<4096; i++) {
        t.store(i,i%256);
        t.tick();
    }
    t.read_all();
    t.d.out_ready = 1;
    for (int n=1; n<=4; n++) {
        t.prepare(n,true,0,1);
        for (int j=1; j<=n; j++) check(t.tick() == (j==n), "bad conflict replay length");
        t.drain();
    }
    // Flush in the middle of a collision, then while draining stalled data.
    for (int n : {1, 2, 3, 5, 12, 20}) {
        t.d.out_ready = 0;
        t.prepare(4,true,0,1);
        for (int j=0; j<n; j++) if (t.tick()) t.d.in_valid = 0;
        t.d.flush = 1;
        t.tick();
        t.d.flush = 0;
    }
    for (int block=0; block<400; block++) {
        int n = block%5 == 0 ? 1 : 1+t.rng()%32;
        for (int k=0; k<n; k++) {
            t.d.in_valid = 0;
            while (t.rng()%5 == 0) t.tick();
            t.prepare(0,block%3 == 0,k,n);
            // Write the upper half of activation memory while the array
            // reads only the lower half. Retain request data across stalls.
            for (int p=0; p<4; p++) t.d.in_a_addr &= ~(1ULL<<(13*p+12));
            do {
                t.d.out_ready = (t.rng()%3) != 0;
                t.store(2048 + t.rng()%2048, k%2 ? 0xf0 : 0x0f);
            } while (!t.tick());
            t.d.mem_req = 0;
        }
    }
    t.drain();
    t.read_all();
    check(t.stalls > 500, "too few output stalls");
    int dense = t.benchmark(64/K,1,false);
    int dw = t.benchmark(9,1,true);
    int conflict = t.benchmark(9,2,true);
    check(dense == 4096/K+27 && dw == 1044 && conflict == 1179, "tile throughput changed");
    std::cout << "PASS tile K" << K << " W" << WEIGHT_WORDS
              << " checked=" << t.outputs << " stalls=" << t.stalls
              << " cycles/64 blocks dense64=" << dense << " DW9=" << dw
              << " DW9_banked2=" << conflict << "\n";
    t.d.final();
}
