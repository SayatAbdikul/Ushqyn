# Phase 9 Tang Nano 20K board test package

Phase 9 meets both latency goals and the extra 30% reduction in burst-memory
simulation. Gowin reports that internal timing passes at 67.5 MHz. Physical
board tests are pending. These results do not establish an MLPerf ranking.

## Latency on the original models

| Mean device time | Keyword spotting (KWS) | Visual wake words (VWW) |
|---|---:|---:|
| Phase 8 total at 54 MHz | 2.2246 ms | 5.2478 ms |
| Phase 9 total at 54 MHz | 1.9153 ms | 4.3200 ms |
| Phase 9 scores at 67.5 MHz | 1.5173 ms | 3.4439 ms |
| **Phase 9 total at 67.5 MHz** | **1.5322 ms** | **3.4557 ms** |
| Absolute goal | 1.8000 ms | 4.0000 ms |
| Limit for a 30% reduction | 1.5572 ms | 3.6735 ms |
| **Reduction from Phase 8** | **31.13%** | **34.15%** |

The [comparison](validation/comparison.json) uses five original KWS inputs
and three original VWW inputs. It gives each input equal weight. It excludes
local models and stress inputs from the means. The score timer stops after
the score write drains. The total includes the Softmax table load, hardware
Softmax and the final probability write through memory drain. The device
loads parameters for each inference. Host window packing, serial upload and
readback are outside both timers, as in [Phase 8](../phase8/README.md).

At [equal clock frequency](validation/control.json), the changes save
13.90% on KWS and 17.68% on VWW. The higher clock supplies the rest of the
gain. The [delayed controller](../../../test/phase8/slow_controller.sv)
adds 1.185 µs per activation acknowledgment and 0.148 µs per refresh
acknowledgment to both designs. This tests sensitivity to slower memory.
It keeps the read data window fixed.

| Delayed memory | Phase 8 | Phase 9 | Reduction |
|---|---:|---:|---:|
| KWS | 2.8926 ms | 1.9810 ms | 31.52% |
| VWW | 8.4819 ms | 5.9044 ms | 30.39% |

Both [delayed runs](validation/slow.json) exceed the absolute goals. Their
relative gains use the [equally delayed Phase 8 runs](../phase8/validation/slow8.json).

## Changes to the accelerator and compiler

- The [sequencer](../../../rtl/phase9/fast_sequencer.sv) permits aligned
  parameter loads in the range `[0x8000, 0xaa00)` during compute. Other
  transfers wait. The [engine](../../../rtl/phase9/fast_engine.sv) switches
  parameter pages on each RUN. Each page has 8 KiB of weights, bias and
  multiplier storage for 256 channels, and 64 shift words. Load a complete
  page before **every** RUN, including after an abort. Use the Phase 9
  programs with the Phase 9 image.
- The [compiler](../../../tools/phase9/programs.py) moves the next tile's
  immutable parameter loads ahead of the engine wait. It leaves activation
  transfers, lookup tables and geometry behind the wait. Mean overlap is
  16,798 cycles for KWS and 27,004 cycles for VWW. The engine and transfer
  counters both include this time. Subtract the overlap once when adding them.
- The [activation banks](../../../rtl/phase9/banks.sv) use an alternate
  layout on retained inputs to stride-two depthwise convolutions. Descriptor
  byte 15 keeps bit 0 for pool broadcast. Bits 3..1 select the read mask.
  Bits 6..4 select the write mask. Mask values 1, 2 and 4 fold row bits 0,
  2 and 3 respectively into the low bank bit by XOR. Zero keeps the original
  layout. Each producer and consumer must select the same layout. VWW bank
  retries fell from 8,904 to 430 cycles.
- The [memory planner](../../../tools/phase9/retention.py) retains four
  output strips and 2,432 packed input bytes across VWW tiles. It checks
  live ranges and transfers only missing regions. VWW transfers fell from
  168,804 to 149,476 bytes. KWS still transfers 35,232 bytes.
- The [SDRAM port](../../../rtl/phase9/hs_sdram_burst_port.sv) registers
  requests and returns each requested pair of words as soon as both are
  available. Queued writes count as dirty. The controller still observes
  the full recovery interval. The UART registers write and response bytes.
  The address generator separates multiplication from origin subtraction.

## Verification and limits

The [memory test](validation/memory.json) checks all 14 cases through the
UART byte interface. It verifies scores, probabilities, transfer counts,
refreshes and final write completion. The [layer monitor](validation/layers.json)
checks all 358 tiles and 1,829,912 written bytes using the frozen integer
reference digests. These tests cover original, local and stress inputs.
They do not measure accuracy on a full dataset.

The [bridge tests](validation/bridge.json) use fixed and stalled memory.
They abort the first read of one parameter page and the 37th read of the
other page in separate runs. The tests check for a late response before
restarting on the same device. [Recovery tests](validation/recovery.json)
also cover a bad opcode, a delayed read and a blocked write.

The [route](validation/route.json) uses 6,788 of 10,368 logic slices,
46 of 46 block memories and 20.5 of 24 DSP blocks. The [timing report](validation/timing.html.gz)
shows a maximum of 67.586 MHz, with 0.019 ns setup slack and 0.338 ns hold
slack. The setup margin is small. The [build log](validation/build.log.gz)
includes the generic input clock routing warning PR1014. Check the clock
lock, serial link and SDRAM phase on the board. A new route needs new timing
checks. The [manifest](manifest.json) binds this image to its build inputs,
program inventory and validation reports.

## Reproduce without a board

Run from the project root with NumPy installed. Replay also needs Verilator
and a C++ compiler. The frozen program archive is in the repository.

```sh
make p9-check PYTHON="$PWD/.venv/bin/python3"
make p9-extract PYTHON="$PWD/.venv/bin/python3"
make p9-replay PYTHON="$PWD/.venv/bin/python3"
```

The first command verifies the package and runs unit tests. The second
extracts the image and programs to `work/phase9/release/`. The last
rebuilds the simulations in a temporary directory and compares the results
with the saved traces.

To route a fresh image with Gowin, use the following commands. The route
tool prints its build directory. Keep the generated controller private.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase9/build.tcl
```

## First board run

1. Run `make p9-extract` as shown above.
2. Load `work/phase9/release/ushqyn.fs` into volatile FPGA memory on the
   GW2AR-LV18QN88C8/I7 revision C. The host verifies the file hash. It
   cannot identify the image already running on the FPGA.
3. Set `PORT` to the board's serial device. Install pySerial in the Python
   environment. Start a session with a new output directory.

```sh
.venv/bin/python3 tools/phase9/board.py --run --port "$PORT" \
  --repeats 10 --output work/phase9/board-session-1
```

4. Check the memory test, output checks and counters. The runner uses
   750,000 baud and writes temporary SDRAM patterns. It excludes the first
   launch of each timed input from the mean.
5. Run [Phase 8](../phase8/README.md#first-board-run) on the same board.
   Compare `original_means` in the two session summaries. For each model,
   Phase 9 must take at most 70% of its measured Phase 8 time to confirm
   the relative goal. Check the absolute limits separately.
