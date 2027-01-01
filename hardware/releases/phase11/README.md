# Phase 11 Tang Nano 20K board test package

Both original models meet their absolute targets in the standard memory
simulation. VWW also reaches the 30% reduction target. KWS falls short.
The FPGA image passes internal timing at 67.5 MHz. Board validation is pending.
These tests do not establish full-dataset accuracy or an official MLPerf result.

## Device latency

| Mean | Keyword spotting (KWS) | Visual wake words (VWW) |
|---|---:|---:|
| Phase 10 total at 67.5 MHz | 0.9200 ms | 2.3179 ms |
| Phase 11 score checkpoint | 0.7339 ms | 1.5662 ms |
| Phase 11 after score checkpoint | 0.0114 ms | 0.0069 ms |
| **Phase 11 total at 67.5 MHz** | **0.7453 ms** | **1.5731 ms** |
| **Reduction from Phase 10** | **18.99%** | **32.13%** |
| Absolute target | 0.8000 ms | 1.7000 ms |
| Limit for a 30% reduction | 0.6440 ms | 1.6225 ms |
| Phase 11 worst normal input | 0.7453 ms | 1.5731 ms |
| Phase 11 with added memory delays | 0.7669 ms | 1.7204 ms |

The [comparison](validation/comparison.json) uses five original KWS inputs
and three original VWW inputs. Each input has equal weight. The means exclude
local models and stress cases. The [input packer](../../../tools/phase11/layout.py)
can reconstruct each [Phase 10](../phase10/README.md) input byte for byte.
The score and probability bytes are unchanged.

Timing starts at sequence launch. The score checkpoint waits for the score
write to finish. Total time includes parameter loads, table transfer, hardware
Softmax and the final probability write through memory drain. Both timers
exclude packing, serial transfers and host readback. The means are
50,305.4 cycles for KWS and 106,185.7 for VWW.

The [delayed run](validation/slow.json) adds 80 clocks to each activation
acknowledgment and 10 to each refresh acknowledgment. It keeps the read
data window fixed. KWS remains below 0.8 ms. VWW exceeds 1.7 ms.
The two memory models test sensitivity to delays. Physical memory latency
remains unknown.

### Where the cycles went

| Mean cycles | KWS Phase 10 | KWS Phase 11 | VWW Phase 10 | VWW Phase 11 |
|---|---:|---:|---:|---:|
| Engine with Softmax | 58,891.0 | 47,250.0 | 123,472.0 | 87,150.0 |
| Transfers outside compute | 3,063.2 | 2,908.4 | 32,495.7 | 18,692.7 |
| Control | 147.0 | 147.0 | 489.0 | 343.0 |

The transfer row excludes direct memory access (DMA) cycles that overlap
computation. Control covers the remaining time. This counts each cycle once.

### What limits KWS

The [issue schedule](../../../rtl/phase11/pipeline/issue.sv) uses 46,640 accepted input
beats per original KWS inference. Four pointwise convolutions use 32,768
beats. Depthwise convolution uses 8,192, the first convolution uses 5,120,
pooling uses 512 and the classifier uses 48. The 30% budget at 67.5 MHz is
43,470 cycles. Even with no other costs, the current array accepts at most
one beat per cycle. Reducing transfer stalls alone cannot close this gap.

## Architecture and compiler

The programmable [array](../../../rtl/phase11/array.sv) keeps 16 cells and
64 signed 8-bit multipliers. Four parallel requantizers now retire four
channels per clock. The [banks](../../../rtl/phase11/pipeline/banks.sv) keep parameters for four
blocks so short reductions can continue while earlier outputs drain.
A pipelined shift-and-add circuit computes geometry. This frees multiplier
capacity for the two additional requantizers.

The [compiler](../../../tools/phase11/programs.py) selects each schedule using
the existing 24-byte descriptor. Byte 15 retains the weight broadcast and
bank layout bits. Bit 7 now selects one of two layouts according to the
operation. Use the Phase 11 programs and input packer with this image.

- For width-five depthwise convolution, each block covers four neighboring
  pixels. Offsets −6, −1, +4 and +9 address four different banks. The first
  beat saves these four outer values. Three more beats each fetch a center
  row and apply its left, center and right weights. Border masks supply the
  input zero point. Each weight row has one extra zero word. This takes
  four beats per block, down from nine.
- For the first VWW convolution, the compiler permutes inputs and weights
  together. A group of four windows stores five 16-byte vectors. The last
  two vectors come from the next row, at offsets 60 and 61. The complete
  packed input shrinks from 64,512 to 46,992 bytes, including bottom padding.
  Two strips share a boundary. Later layers reuse activation memory only
  after earlier reads finish. The tile count falls from 45 to 33. The
  [lifetime test](../../../test/phase11/test_programs.py) checks the addresses
  of the retained blocks.
- Other eligible stride-one depthwise layers read centers and outer pixels
  separately in six beats. Stride-two layers keep the nine-tap path.
  Four-way pooling masks the last partial group and writes the output zero
  point to unused spatial slots. Dense layers can use zero weight padding
  to fill all four products per cell. The compiler also places eligible
  descriptors in the last cache line of the shift transfer.

## Verification

The [route](validation/route.json) uses 8,973 of 10,368 logic slices,
all 46 block memories and all 24 digital signal processing blocks.
The [resource report](validation/resources.txt.gz) lists 64 `MULT9X9` and
four `MULT36X36` units. The [timing report](validation/timing.html.gz)
gives a maximum of 67.835 MHz, 0.073 ns setup slack and zero setup or
hold violations. The [build log](validation/build.log.gz) includes warning
PR1014 about generic input clock routing. Check clock lock, serial
communication and external memory on the board. Recheck timing after any new route.

- The [memory simulation](validation/memory.json) checks all 14 original,
  local and stress cases. It checks refreshes, transfer counts and both write
  checkpoints. The [control run](validation/control.json) limits reads to
  64 bytes and checks the same work.
- The [layer monitor](validation/layers.json) verifies 286 tile runs
  and 1,772,312 written bytes. It compares raw and written values
  with the frozen integer reference. It checks repeated blocks for equality
  and reconstructs the reference strip order. It also verifies every
  pooling padding byte.
- The [bridge](validation/bridge.json) and [recovery](validation/recovery.json)
  tests cover stalls, aborted parameter loads, invalid instructions, a delayed
  read, a blocked write and a fresh run after each error.
- The [directed tests](../../../test/phase11/units.sv) cover dense tails,
  extreme products, width-five borders, an interrupted block, pooling tails
  and memory boundaries. The [serial loopback](validation/diagnostics.json)
  runs the board client against simulated hardware at the byte interface.

## Offline use

Use Python with NumPy. The full replay also requires Verilator, Make and a
C++ compiler. No board or vendor tools are needed to verify or extract the image.

```sh
make p11-check PYTHON="$PWD/.venv/bin/python3"
make p11-extract PYTHON="$PWD/.venv/bin/python3"
make p11-replay PYTHON="$PWD/.venv/bin/python3"
```

The first command verifies the [manifest](manifest.json) and runs unit tests.
It requires both absolute goals and the 30% VWW reduction. It reports the
KWS shortfall separately.
The second extracts the image and programs to `work/phase11/release/`.
The last rebuilds seven simulation jobs and compares their traces with the
saved results.

For a new Gowin build, keep the generated controller private. The route tool
prints the build directory.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase11/pipeline.tcl
```

## First board run

1. Run `make p11-extract` as shown above.
2. Load `work/phase11/release/ushqyn.fs` into volatile FPGA memory on the
   GW2AR-LV18QN88C8/I7 revision C. The runner checks the file hash. It cannot
   identify the active image.
3. Install pySerial and set `PORT` to the board's serial device.
4. Run the client at 750,000 baud with a new output directory.

```sh
.venv/bin/python3 tools/phase11/board.py --run --port "$PORT" \
  --repeats 10 --output work/phase11/board-session-1
```

5. Check `summary.json` and `executions.jsonl`. Before timed runs the client
   writes test patterns to external memory and activation memory. It checks a
   2,061-byte transfer and the three bytes after it.
6. Repeat the [Phase 10 board run](../phase10/README.md#first-board-run) on
   the same board. Compare the mean device times for the original models.
   A 30% reduction requires at most 70% of the measured Phase 10 time.
