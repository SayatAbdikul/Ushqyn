# Phase 14 board test package for the Tang Nano 20K

The programmable INT8 accelerator passes internal timing at 72 MHz.
Both original models run faster than in Phase 13 in simulation.
The means miss the absolute targets and the 30% reduction targets.
Board measurements, full dataset accuracy and energy measurements are pending.
These results do not constitute an MLPerf Tiny submission.

## Simulated device latency

| Metric | Keyword spotting (KWS) | Visual wake words (VWW) |
|---|---:|---:|
| Phase 13 total | 0.4577 ms | 1.0504 ms |
| Phase 14 through score write | 0.4117 ms | 0.9368 ms |
| **Phase 14 through final write** | 0.4224 ms | 0.9432 ms |
| Reduction from Phase 13 | 7.71% | 10.21% |
| Slowest original input | 0.4289 ms | 0.9467 ms |
| Mean with extra memory delays | 0.4331 ms | 1.0308 ms |
| Absolute goal | 0.3800 ms | 0.8200 ms |
| Limit for a 30% reduction | 0.3204 ms | 0.7353 ms |

The [comparison](validation/comparison.json) uses the same five KWS and
three VWW inputs as Phase 13. It assigns each ordinary original input equal
weight. Local models and stress tests do not contribute to these means.
The number of nonzero activations depends on the input.

Timing starts at sequence launch. It includes the input and parameter
transfers, all layers and the score write. Total latency also includes the
Softmax table transfer, hardware Softmax and the final probability write
until memory drains. It excludes host packing, serial upload and readback.

| Mean cycles | KWS | VWW |
|---|---:|---:|
| Phase 13 total | 34,326.6 | 78,783.3 |
| Phase 14 engine and Softmax | 28,579.2 | 65,430.3 |
| Transfers outside computation | 1,687.4 | 2,143.0 |
| Other control | 145.0 | 337.0 |
| **Phase 14 total** | 30,411.6 | 67,910.3 |
| Budget for the absolute goal | 27,360.0 | 59,040.0 |
| Budget for a 30% reduction | 23,067.5 | 52,942.4 |

The transfer counts exclude 7,441.6 KWS cycles and
21,187.0 VWW cycles that overlap computation.
At 72 MHz, meeting the absolute goals requires another 3,052 cycles
saved on KWS and 8,871 on VWW, rounded up to whole cycles. A 30%
reduction from Phase 13 requires savings of 7,345 and 14,968 cycles.
Even with zero transfer and control overhead, the engine and Softmax
would take 0.3969 ms for KWS and 0.9088 ms for VWW. Both models need
faster computation to reach the targets at this clock rate.

At fixed cycle counts, the absolute goals require about 80.0 MHz for
KWS and 82.8 MHz for VWW. A 30% reduction requires 94.9 MHz and
92.4 MHz. These estimates ignore changes in refresh timing.

## Accelerator and compiler

- The [array](../../../rtl/phase14/array.sv) keeps all 64 signed 9-bit
  multipliers. Each sparse step now reads 512 bits of weights.
  It can process a single pixel across 64 output channels. This avoids
  multiplying by zero when only one pixel of a pair needs the channel.
  A 32-output tile processes two pixels with duplicate weights.
  The output pipeline still handles four values per clock.
- The [weight memory](../../../rtl/phase14/mirror.sv) uses the spare
  addresses of the first four banks to mirror the other four banks
  during each upload. This limits dense reads to a two-way selection
  and keeps sparse reads at 512 bits. No additional transfers are needed.
- The [scanner](../../../rtl/phase14/short_rows.sv) fills one page while the
  array consumes the other. It skips quantized zeros and masks the three
  padded KWS positions. Single-pixel rows support up to 108 input channels.
  Paired rows support up to 60. The compiler checks partial sums, bias
  adjustments and the 8 KiB limit on each alternating weight page.
- The [compiler](../../../tools/phase14/programs.py) selects sparse execution
  for original KWS tiles 0, 2, 4, 6 and 8. Original VWW tiles 12, 14, 16
  and 18 use single pixels. Tiles 10 and 20 use pairs. Tile indices start
  at zero. Tile 14 also loads the final 3,584 bytes of tile 16 into the
  same weight page. A later transfer replaces only the prefix.
- Both VWW models start the first convolution of each strip while the
  input arrives. The [issuer](../../../rtl/phase14/compact_issue.sv) waits
  for all rows of the current window. The [engine](../../../rtl/phase14/stream_engine.sv)
  defers a conflicting input write to give the result priority.
  Only the compiled RGB layouts may issue RUN directly after transfers
  of 16,704 bytes to offset 4,096 or 12,096 bytes to offset 12,544.
  Insert a DMA wait for other uses of those address and size pairs.
- Each 64-bit coefficient stores the exact bias, multiplier and shift.
  The compiler rejects any value that cannot round-trip. For the original
  models it places the next descriptor in the final 64-byte coefficient
  line to save a memory read. The local models still use their activation
  tables and dense programs.
- The [command memory](../../../rtl/phase14/scratchpad.sv) holds 256
  instructions in two block RAMs. Byte writes use a read, merge and write
  sequence. Use the matching Phase 14 programs and the
  [Phase 13 input packer](../../../tools/phase13/layout.py).
  Sparse mode uses bit 7 of descriptor byte 19. Byte 5 gives the number of
  output groups of four. Values above eight select single-pixel mode.
  Bytes 20 through 23 store the last spatial pair index, including padding.
- The [memory port](../../../rtl/phase14/hs_sdram_burst_port.sv) stores
  pending writes in eight independent byte banks. This frees 512 registers
  while retaining byte masks for partial writes.

## Verification

The [route](validation/route.json) uses 9,424 of 10,368 logic
slices, all 46 block RAMs and all 24 DSP blocks.
The [timing report](validation/timing.html.gz) gives 72.030 MHz
with zero setup and hold violations. Internal timing cannot establish
external memory timing or serial operation. Check clock lock and memory
operation on the board. See the [build log](validation/build.log.gz).
The smallest setup margin is 0.006 ns. Gowin reports PR1014 for generic
clock routing on `sys_clk_d`. Check for clock skew on the board.

The 75 MHz trial failed routing. The 84 MHz trial routed, but the
timing report showed 2,128 setup violations and a maximum frequency of
49.373 MHz for that placement. The simulated 84 MHz latencies of
0.3620 ms KWS and 0.8085 ms VWW assume a clock that this build cannot
sustain. The package contains only the 72 MHz image.

The [layer checks](validation/layers.json) verify 286 tiles and
1,757,464 bytes. All 14 executions match the reference scores
and probabilities. The [normal](validation/memory.json),
[delayed](validation/slow.json) and [single-line](validation/control.json)
runs check memory traffic and completion. Delayed memory adds 80 clocks per
activation acknowledgment and 10 per refresh acknowledgment.
The [bridge](validation/bridge.json), [recovery](validation/recovery.json)
and [diagnostic](validation/diagnostics.json) tests cover stalls, aborts,
arithmetic, memory boundaries and the serial client.

## Offline checks

Run from the repository root with Python, NumPy, Verilator, Make and a C++
compiler.

```sh
make p14-check PYTHON="$PWD/.venv/bin/python3"
make p14-extract PYTHON="$PWD/.venv/bin/python3"
make p14-replay PYTHON="$PWD/.venv/bin/python3"
```

The first command verifies the [manifest](manifest.json), reference
outputs, timing and improvement over Phase 13. It also runs the unit tests.
The second command extracts the image and programs. The third repeats
all seven simulations. Use `make p14-simulate` to simulate edited sources
independently of the archive. The separate performance checks
`make p14-goals` and `make p14-stretch` both fail on this image.

For a new route, use the matching Gowin installation and controller.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase14/mirror72.tcl
```

## First board run

1. Run the extraction command above.
2. Load `work/phase14/release/ushqyn.fs` into volatile memory on the
   GW2AR-LV18QN88C8/I7 revision C.
3. Install pySerial and set `PORT` to the board's serial device.
4. Run the client at 750,000 baud with a new output directory.

```sh
.venv/bin/python3 tools/phase14/board.py --run --port "$PORT" \
  --repeats 10 --output work/phase14/board-session-1
```

5. Inspect `summary.json` and `executions.jsonl`. The client checks the
   command memory boundary and a 2,061-byte transfer before loading programs.
   It verifies the image on disk. It cannot identify the exact image on the board.
6. Compare the same inputs with [Phase 13](../phase13/README.md#first-board-run)
   on the same board. Use each image's own client for this comparison.
