// Exact integer oracle and a ready/valid scoreboard for phase7_post.
#include "Vphase7_post.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

static void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static int oracle(int32_t sum, int32_t bias, int32_t mult, int shift, int zp) {
    const int64_t scaled = (int64_t(sum)+bias) * mult;
    uint64_t magnitude = scaled < 0 ? -scaled : scaled;
    if (shift) magnitude += uint64_t(1) << (shift-1);
    const int64_t rounded = magnitude >> shift;
    const int64_t result = (scaled < 0 ? -rounded : rounded) + zp;
    return int(std::max<int64_t>(-128, std::min<int64_t>(127, result)));
}

struct Driver {
    Vphase7_post d;
    std::mt19937 rng{73011};
    static constexpr int empty = 256;
    std::array<int, 7> pipeline;
    int cycles = 0, outputs = 0, stalls = 0;
    bool randomize = false;

    bool tick() {
        check(++cycles < 500000, "post progress timeout");
        d.clk = 0;
        d.eval();
        bool accepted = d.in_ready && d.in_valid;
        if (!d.rst_n || d.flush) {
            check(!d.out_valid && !d.in_ready, "reset or flush leaked a token");
            pipeline.fill(empty);
        } else {
            bool valid = pipeline.back() != empty;
            check(d.out_valid == valid, "wrong output latency");
            check(d.in_ready == (!valid || d.out_ready), "wrong backpressure");
            if (valid) {
                check(int8_t(d.out_value) == pipeline.back(), "wrong rounded or clipped output");
                if (d.out_ready) outputs++;
                else stalls++;
            }
            if (d.in_ready) {
                for (int i=6; i; --i) pipeline[i] = pipeline[i-1];
                pipeline[0] = accepted ? oracle(d.in_sum, d.in_bias, d.in_multiplier,
                                                d.in_shift, int8_t(d.in_zp)) : empty;
            }
        }
        d.clk = 1;
        d.eval();
        return accepted;
    }

    void send(int32_t sum, int32_t bias, int32_t mult, int shift, int zp) {
        d.in_valid = 0;
        while (randomize && rng()%5 == 0) {
            d.out_ready = rng()%2;
            tick();
        }
        d.in_valid = 1;
        d.in_sum = sum;
        d.in_bias = bias;
        d.in_multiplier = mult;
        d.in_shift = shift;
        d.in_zp = zp;
        do {
            d.out_ready = !randomize || rng()%4 != 0;
        } while (!tick());
    }
};

int main() {
    Driver t;
    t.d.rst_n = 0;
    t.tick();
    t.d.rst_n = 1;
    // Every representable half and its two neighboring input values.
    for (int shift=1; shift<=63; ++shift) {
        int exp = std::min(shift-1,30);
        int64_t halfway = int64_t(1) << (shift-1-exp);
        for (int sign : {-1,1}) for (int delta : {-1,0,1}) {
            int64_t input = sign*(halfway+delta);
            if (input < 2LL*INT32_MIN || input > 2LL*INT32_MAX) continue;
            int32_t sum = int32_t(std::max<int64_t>(INT32_MIN, std::min<int64_t>(INT32_MAX, input)));
            for (int zp : {-128,-1,0,1,127}) t.send(sum, int32_t(input-sum), 1<<exp, shift, zp);
        }
    }
    for (int v=-260; v<=260; v++)
        for (int zp=-128; zp<=127; zp++) t.send(v,0,1,0,zp);
    for (int shift=0; shift<=63; shift++) {
        t.send(INT32_MIN, INT32_MIN, INT32_MAX, shift, 127);
        t.send(INT32_MAX, INT32_MAX, INT32_MAX, shift, -128);
        t.send(INT32_MIN, INT32_MAX, 0, shift, -1);
    }
    check(t.outputs == t.cycles-8, "gap in continuous stream");
    t.randomize = true;
    for (int i=0; i<40000; i++) {
        if (i%127 == 0) {
            t.d.out_ready = 0;
            t.d.flush = 1;
            t.tick();
            t.d.flush = 0;
        }
        int32_t sum = t.rng(), bias = t.rng(), mult = t.rng() & INT32_MAX;
        int shift = t.rng()%64, zp = int8_t(t.rng());
        t.send(sum, bias, mult, shift, zp);
    }
    t.d.in_valid = 0;
    t.d.out_ready = 1;
    for (int i=0; i<8; i++) t.tick();
    check(!t.d.out_valid && t.stalls > 1000, "missing drain or stalls");
    std::cout << "PASS post checked=" << t.outputs << " stalls=" << t.stalls
              << " cycles=" << t.cycles << "\n";
    t.d.final();
}
