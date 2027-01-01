# Phase 13 board test package for the Tang Nano 20K

The programmable INT8 accelerator passes internal timing at 75 MHz.
The original keyword spotting (KWS) and visual wake words (VWW) models
both run faster than in Phase 12. Both miss the absolute and 30% goals.
These are simulations on a small input set. Physical tests, full dataset
accuracy and power measurements are pending. This is not an MLPerf submission.

## Device latency

| Metric | KWS | VWW |
|---|---:|---:|
| Phase 12 total | 0.5320 ms | 1.2099 ms |
| Phase 13 through score write | 0.4475 ms | 1.0443 ms |
| **Phase 13 through final write** | **0.4577 ms** | **1.0504 ms** |
| Reduction from Phase 12 | 13.97% | 13.18% |
| Slowest ordinary input | 0.4653 ms | 1.0598 ms |
| Mean with extra memory delays | 0.4780 ms | 1.1734 ms |
| Absolute goal | 0.4000 ms | 0.8500 ms |
| Limit for a 30% reduction | 0.3724 ms | 0.8469 ms |

The [comparison](validation/comparison.json) gives equal weight to five
original KWS inputs and three original VWW inputs. It excludes local
models and stress cases from these means. Execution time depends on
activation values. Larger input sets can change the averages.

The timer starts at sequence launch. It includes all input and parameter
reads, execution, the score write, the Softmax table load, hardware Softmax
and the final probability write through memory drain. Host input packing,
serial upload and readback are outside the interval.

| Mean cycles | KWS | VWW |
|---|---:|---:|
| Phase 12 total | 39,901.2 | 90,739.0 |
| Phase 13 engine and Softmax | 32,415.4 | 68,096.0 |
| Transfers outside compute | 1,764.2 | 10,354.3 |
| Other control | 147.0 | 333.0 |
| **Phase 13 total** | **34,326.6** | **78,783.3** |
| Budget for the absolute goal | 30,000 | 63,750 |
| Budget for a 30% reduction | 27,930.8 | 63,517.3 |

The transfer row subtracts 8,339.8 KWS cycles and 14,428.0 VWW cycles
that already overlap computation. At 75 MHz, the absolute targets
require 4,326.6 fewer cycles for KWS and 15,033.3 fewer cycles for VWW.
At fixed cycle counts, those targets would require 85.8 MHz and
92.7 MHz. These estimates ignore changes in refresh timing.

Even if all transfers and control took zero time, the engine and Softmax
would still take 0.4322 ms for KWS and 0.9079 ms for VWW at 75 MHz.
Both exceed the absolute goals. With the current transfer and control
costs, a 30% reduction from Phase 12 needs another 6,396 cycles saved
on KWS and 15,267 cycles on VWW, rounded up to whole cycles.

## Accelerator and compiler

- The [array](../../../rtl/phase13/array.sv) uses 64 signed 9-bit
  multipliers and 64 independent partial sums. Dense operations reduce
  four sums per result. A sparse operation broadcasts one active input
  channel to 32 output channels for each of two pixels. A 256-bit read
  supplies both pixels. The output pipeline processes four values per clock.
- The [scanner](../../../rtl/phase13/rows.sv) fills four lists on one page
  while the array consumes the other. It keeps a channel if either pixel
  differs from the quantized zero. It reads the lists in sequence, so an
  uneven distribution of live channels no longer stalls the shorter lists.
- The [compiler](../../../tools/phase13/programs.py) selects this path for
  KWS tiles 0, 2, 4, 6 and 8 and VWW tiles 10, 12, 14, 16, 18 and 20.
  Tile numbers start at zero. It rebases the bias, bounds all partial
  sums and pads weights to 32 outputs. The engine suppresses padded
  channel writes. Two alternating pages let the compiler load the last
  3,584 weight bytes of VWW tile 16 during tile 13.
- The [input packer](../../../tools/phase13/layout.py) stores 58 KWS rows
  of 16 bytes each. A four-byte copy of the next window handles pairs
  that cross a row boundary. This cuts original KWS input reads from
  5,120 to 928 bytes. The local KWS program retains its dense layout.
- Three 16-byte words store a 2-by-8 RGB block. The VWW reader uses
  neighboring pixels and a one-row overlap between strips. Total reads
  fall from 38,336 to 28,800 bytes for both VWW variants. The input file
  contains 28,224 bytes. The two transfers share 576 bytes.
- Use only the matching Phase 13 programs and input packer. For a sparse
  tile, bit 7 of descriptor byte 19 selects the paired path. Bytes 20
  through 23 encode the last pair index, including spatial padding.
  Bit 6 selects KWS temporal pairing. Dense tiles keep their Phase 12
  address fields.

## Verification

The [route](validation/route.json) uses 9,444 of 10,368 logic slices,
all 46 block RAMs and all 24 DSP blocks. The [timing report](validation/timing.html.gz)
gives 75.058 MHz with zero setup and hold violations. The smallest
setup margin is only 0.010 ns.
Check clock lock and SDRAM operation on the board. The
[build log](validation/build.log.gz) reports PR1014 for generic clock routing.
Internal timing does not verify external memory delays or serial signaling.

The 78 MHz and 81 MHz trials had 440 and 981 setup violations,
respectively. A separate 84 MHz trial changed the pipeline and had
1,311 setup violations. Only the 75 MHz image is in this package.

The [layer checks](validation/layers.json) cover 286 tiles and 1,757,464 written
bytes. They reconstruct the logical tensor order before comparing with the
frozen reference. All 14 executions match the score and probability bytes.
The [normal](validation/memory.json), [delayed](validation/slow.json) and
[single-line](validation/control.json) runs check memory traffic and
completion. The delayed run adds 80 clocks per activation acknowledgment
and 10 per refresh acknowledgment. The [bridge](validation/bridge.json),
[recovery](validation/recovery.json) and [diagnostic](validation/diagnostics.json)
runs cover stalls, aborts, arithmetic, memory boundaries and serial client
loopback. The [multiplier check](../../../test/phase13/check_multiplier.py)
compares all 131,072 signed operand combinations and clock holds against
the installed Gowin simulation model.

## Offline checks

Run from the repository root with Python, NumPy, Verilator, Make and a C++
compiler. The optional multiplier comparison also needs Icarus Verilog
and the Gowin GW2A simulation library.

```sh
make p13-check PYTHON="$PWD/.venv/bin/python3"
make p13-extract PYTHON="$PWD/.venv/bin/python3"
make p13-replay PYTHON="$PWD/.venv/bin/python3"
.venv/bin/python3 test/phase13/check_multiplier.py
```

The first command verifies the [manifest](manifest.json), reference
outputs, timing and improvement over Phase 12. It also runs the unit tests.
The second extracts the image and programs. The third repeats all seven
simulations. The two stricter performance checks below fail on this image.

```sh
make p13-goals PYTHON="$PWD/.venv/bin/python3"
make p13-stretch PYTHON="$PWD/.venv/bin/python3"
```

For a new route, use the matching Gowin installation and controller.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase13/windows75.tcl
```

## First board run

1. Run the extraction command above.
2. Load `work/phase13/release/ushqyn.fs` into volatile memory on the
   GW2AR-LV18QN88C8/I7 revision C. The client checks the file on disk.
   It cannot identify the image loaded on the board.
3. Install pySerial and set `PORT` to the board's serial device.
4. Run the 750,000 baud client with a new output directory.

```sh
.venv/bin/python3 tools/phase13/board.py --run --port "$PORT" \
  --repeats 10 --output work/phase13/board-session-1
```

5. Inspect `summary.json` and `executions.jsonl`. The preflight writes
   a test pattern and checks 2,061 bytes, including the transfer boundary.
6. Compare score and final latency with [Phase 12](../phase12/README.md#first-board-run)
   on the same board. For each image use its own board client.
