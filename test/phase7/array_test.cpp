// Verilator driver for the isolated arithmetic pipeline. See run_array.py.
#include "Vphase7_array.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <random>
#include <stdexcept>

using Block = std::array<int32_t, 16>;
static constexpr int K = PHASE7_K;
static constexpr int BITS = PHASE7_BITS;
static constexpr int OVERLAPPED = PHASE7_OVERLAP;
static std::mt19937 rng(7017);

static uint64_t random_word() {
    uint64_t upper = rng();
    return (upper << 32) | rng();
}

static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}

static int byte_at(uint64_t word, int n) {
    int v = (word >> (8*n)) & 255;
    return v < 128 ? v : v - 256;
}

struct Driver {
    Vphase7_array d;
    Block sums{};
    std::deque<Block> pending;
    int index = 0, cycles = 0, beats = 0, outputs = 0;
    int blocked_in = 0, blocked_out = 0;
    bool partial = false, hold = false;

    // Form a mathematical reference solely from accepted operands.
    void sample() {
        if (d.in_first) sums.fill(0);
        for (int i = 0; i < 16; i++) {
            const int pixel = i / 4, channel = i % 4;
            if (d.in_depthwise)
                sums[i] += byte_at(d.in_dw[pixel], channel)*byte_at(d.in_w, channel);
            else
                for (int k = 0; k < K; k++)
                    sums[i] += byte_at(d.in_x, 4*k + pixel)*byte_at(d.in_w, 4*k + channel);
            check(sums[i] >= -(1LL << (BITS-1)) && sums[i] < (1LL << (BITS-1)),
                  "test exceeded accumulator bound");
        }
        beats++;
        partial = !d.in_last;
        if (d.in_last) pending.push_back(sums);
    }

    bool tick() {
        check(++cycles < 1000000, "progress timeout");
        d.clk = 0;
        d.eval();
        bool accepted = d.in_valid && d.in_ready;
        if (!d.rst_n || d.flush) {
            check(!accepted && !d.out_valid && !d.busy, "flush handshake");
            pending.clear();
            index = 0;
            partial = hold = false;
        } else {
            check(d.busy == (partial || !pending.empty()), "busy mismatch");
            check(!hold || d.out_valid, "lost stalled output");
            hold = d.out_valid && !d.out_ready;
            if (hold) blocked_out++;
            if (d.in_valid && !d.in_ready) blocked_in++;
            if (d.out_valid) {
                check(!pending.empty(), "unsolicited output");
                check(d.out_index == index && static_cast<int32_t>(d.out_sum) == pending.front()[index],
                      "wrong sum or order");
                if (d.out_ready) {
                    outputs++;
                    if (++index == 16) {
                        index = 0;
                        pending.pop_front();
                    }
                }
            }
            if (accepted) sample();
        }
        d.clk = 1;
        d.eval();
        return accepted;
    }

    void clear(bool reset) {
        d.rst_n = !reset;
        d.flush = !reset;
        tick();
        d.rst_n = 1;
        d.flush = 0;
        d.in_valid = 0;
        d.out_ready = 1;
        tick();
    }

    void drain() {
        d.in_valid = 0;
        d.out_ready = 1;
        while (!pending.empty()) tick();
        check(!partial && !d.busy, "incomplete drain");
    }

    void block(int length, bool dw, bool stalls, bool extreme = false) {
        int step = dw ? 1 : K;
        for (int j = 0; j < length; j += step) {
            d.in_valid = 0;
            while (stalls && rng()%4 == 0) {
                d.out_ready = rng()%2;
                tick();
            }
            d.in_valid = 1;
            d.in_first = j == 0;
            d.in_last = j + step >= length;
            d.in_depthwise = dw;
            d.in_x = extreme ? 0x8080808080808080ULL : random_word();
            d.in_w = extreme ? 0x8080808080808080ULL : random_word();
            if (j + step > length) d.in_w &= 0xffffffffULL;
            for (int p = 0; p < 4; p++) d.in_dw[p] = rng();
            do {
                d.out_ready = !stalls || rng()%3 != 0;
            } while (!tick());
        }
        d.in_valid = 0;
    }

    int run(int length, bool dw) {
        const int count = 64;
        int start = cycles;
        for (int j = 0; j < count; j++) block(length, dw, false);
        drain();
        const int beats_per_block = dw ? length : (length+K-1)/K;
        // Two pipeline cycles from the last input to capture. In serial
        // mode the last output can coincide with the next first input.
        int period = OVERLAPPED ? std::max(16, beats_per_block) : beats_per_block + 17;
        check(cycles - start == beats_per_block + 18 + (count-1)*period, "throughput changed");
        return cycles - start;
    }
};

int main() {
    Driver t;
    auto &d = t.d;
    t.clear(true);
    // Both paired products attain +16384. Their sum needs 17 signed bits.
    t.block(BITS == 32 ? 127 : 63, false, false, true);
    t.drain();
    for (int i = 0; i < 256; i++) t.block(1+rng()%113, i%3 == 0, true);
    t.drain();
    // Abort a partial block, a final beat in flight, and stalled snapshots.
    for (int i = 0; i < 24; i++) {
        d.in_valid = d.in_first = 1;
        d.in_last = i%6 != 0;
        d.out_ready = 0;
        check(t.tick(), "unexpected refusal at idle");
        d.in_first = d.in_valid = 0;
        for (int j = 0; j < i%6; j++) t.tick();
        t.clear(i%2 != 0);
        t.block(1, i%2, true);
        t.drain();
    }
    if (OVERLAPPED) {
        // Fill the holding register and pipeline while the sink is blocked.
        d.in_valid = d.in_first = d.in_last = 1;
        d.out_ready = 0;
        for (int i = 0; i < 24; i++) t.tick();
        check(t.hold && !d.in_ready, "missing backpressure");
        t.clear(false);
    }
    int pw = t.run(64, false);
    int dw = t.run(9, true);
    int short_blocks = t.run(1, false);
    check(t.blocked_in && t.blocked_out, "missing stalls");
    std::cout << "PASS K" << K << " A" << BITS << " overlap=" << OVERLAPPED
              << " beats=" << t.beats << " checked=" << t.outputs
              << " blocked_in=" << t.blocked_in << " blocked_out=" << t.blocked_out
              << " cycles/64 blocks PW64=" << pw << " DW9=" << dw
              << " PW1=" << short_blocks << "\n";
    d.final();
}
