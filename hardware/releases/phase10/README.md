# Phase 10 Tang Nano 20K board test package

Phase 10 meets both latency goals and reduces both times by more than 30%
in the standard SDRAM simulation. The FPGA image passes internal timing at
67.5 MHz. Board validation is pending. These tests do not establish a
full-dataset accuracy result or an official MLPerf ranking.

## Device latency

| Mean at 67.5 MHz | Keyword spotting (KWS) | Visual wake words (VWW) |
|---|---:|---:|
| Phase 9 total | 1.5322 ms | 3.4557 ms |
| Phase 10 with reads limited to 64 bytes | 0.9701 ms | 2.9168 ms |
| Phase 10 score checkpoint | 0.9104 ms | 2.3113 ms |
| **Phase 10 total** | **0.9200 ms** | **2.3179 ms** |
| **Reduction from Phase 9** | **39.95%** | **32.93%** |
| Absolute goal | 0.9500 ms | 2.5000 ms |
| Limit for a 30% reduction | 1.0725 ms | 2.4190 ms |

The [comparison](validation/comparison.json) uses the same five original
KWS inputs and three original VWW inputs as [Phase 9](../phase9/README.md).
Each input has equal weight. The means exclude local models and stress inputs.
The programs, inputs and expected outputs are byte-identical to Phase 9.

Timing starts at sequence launch. The score checkpoint waits for the score
write to finish. The total also includes the table load, hardware Softmax
and the last probability write through memory drain. Each run loads its
parameters. Both timers exclude host input packing, serial transfer and
readback. Mean totals are 62,101.2 cycles for KWS and 156,456.7 cycles for VWW.

### Sensitivity to memory delays

The [delayed test](validation/slow.json) adds 80 clocks to each activation
acknowledgment and 10 clocks to each refresh acknowledgment. It keeps the
read data window fixed. The [Phase 9 delayed test](../phase9/validation/slow.json)
uses the same delays. These are sensitivity tests. Neither memory model
predicts the exact physical response time.

| Delayed memory | Phase 9 | Phase 10 | Reduction |
|---|---:|---:|---:|
| KWS | 1.9810 ms | 0.9430 ms | 52.40% |
| VWW | 5.9044 ms | 2.6114 ms | 55.77% |

KWS still meets 0.95 ms. VWW exceeds 2.5 ms by 0.1114 ms.

## Architecture

The [array](../../../rtl/phase10/array.sv) has 16 cells arranged as four
pixels by four output channels. Each cell can add four signed 8-bit
products to one accumulator per clock. Two carry-save stages in logic
combine the products. The 18-bit signed term can represent four products
of −128 times −128. The 21-bit accumulator retains the compiler's existing
range limit. Two output lanes apply bias and scaling.

The [address generator](../../../rtl/phase10/issue.sv) selects the number
of products per cell from each descriptor. Dense layers use four when
the reduction length, padded to an even number, is divisible by four.
Other dense layers use two. Depthwise convolution and pooling use one.
The [weight memory](../../../rtl/phase10/banks.sv) reads four 32-bit banks
in parallel. A 64-bit transfer fills two banks at a time on the inactive
page. The [Phase 9 compiler](../../../tools/phase9/programs.py) still
schedules these transfers, reuses input windows and retains intermediate strips.

The [direct memory access engine](../../../rtl/phase10/fast_dma.sv) signals
the last 64-byte line of a read within the current 1 KiB row. It uses
`0xc0 | last_line` on the unused read strobes. Serial reads keep a
one-hot strobe and fetch one line. Write masks keep their original meaning.
The [SDRAM port](../../../rtl/phase10/hs_sdram_burst_port.sv) limits each
read to 16–256 words. A command cannot cross the row boundary.
The [Gowin controller guide, Table 5-2](https://www.gowinsemi.com/upload/database_doc/2265/document/68f697b42e222.pdf#page=14)
specifies the length encoding. The [controller configuration](../../phase4_sdram/README.md)
uses 32-bit words and eight column bits.

The port stores the last eight complete 64-bit pairs with their line tags.
It can return a pair every two clocks. A late request for an evicted pair
causes another read. Writes invalidate the buffer. The 64-byte write
combiner, refresh policy and 16-clock recovery interval remain in use.

The [control run](validation/control.json) masks only the read hint.
Enabling it reduces VWW read commands from 2,257 to 279 and saves 0.599 ms.
KWS read commands fall from 552 to 69. The work and transferred byte
counts at the DMA interface stay the same.

## Verification

- The [memory simulation](validation/memory.json) checks 14 original, local
  and stress cases. It verifies scores, probabilities, refreshes, DMA byte
  counts, read responses and both write checkpoints.
- The [layer monitor](validation/layers.json) checks all 358 tiles against
  the frozen reference digests. It covers 1,829,912 written bytes.
- The [bridge](validation/bridge.json) and [recovery](validation/recovery.json)
  runs cover memory stalls, aborted parameter loads, an invalid opcode,
  a delayed read, a blocked write and restart on the same device.
- The [diagnostics](validation/diagnostics.json) exercise dense lengths
  from 1 through 20 and selected lengths up to 256. They check extreme
  products, row streaming, eviction, masked writes and the last SDRAM word.
  The Python board client also runs its memory tests and two original
  programs against the simulated serial byte interface.

The [routed design](validation/route.json) uses 8,012 of 10,368 logic
slices, all 46 block memories and 20.5 of 24 digital signal processing
blocks. The [resource report](validation/resources.txt.gz) lists 64
`MULT9X9` primitives, two `MULT36X36` units and one `MULT18X18` unit.
The [timing report](validation/timing.html.gz) gives a maximum of 67.600 MHz
and zero setup or hold violations. Setup slack is only 0.022 ns.
The [build log](validation/build.log.gz) includes warning PR1014 for
generic input clock routing. Check clock lock, serial communication and
SDRAM behavior on the board. A new route needs a fresh timing check.

## Reproduce without a board

Run from the repository root with Python and NumPy. Replay also needs
Verilator and a C++ compiler.

```sh
make p10-check PYTHON="$PWD/.venv/bin/python3"
make p10-extract PYTHON="$PWD/.venv/bin/python3"
make p10-replay PYTHON="$PWD/.venv/bin/python3"
```

The first command verifies the [manifest](manifest.json) and runs unit
tests. The second extracts the image and programs to `work/phase10/release/`.
The last rebuilds all seven simulation jobs and checks the saved results.

For a fresh Gowin build, keep the generated controller private. The route
tool prints its build directory.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase10/build.tcl
```

## First board run

1. Run `make p10-extract` as shown above.
2. Load `work/phase10/release/ushqyn.fs` into volatile FPGA memory on the
   GW2AR-LV18QN88C8/I7 revision C. The runner checks the file hash. It
   cannot identify the image already running on the board.
3. Install pySerial and set `PORT` to the board's serial device.
4. Start the runner at 750,000 baud with a new output directory.

```sh
.venv/bin/python3 tools/phase10/board.py --run --port "$PORT" \
  --repeats 10 --output work/phase10/board-session-1
```

5. Check `summary.json` and `executions.jsonl`. The runner writes temporary
   patterns to SDRAM and the activation scratchpad. It checks a 2,061-byte
   transfer across two full rows and a five-byte tail. It verifies that
   the following three bytes remain intact. These checks precede timed runs.
6. Repeat the [Phase 9 board run](../phase9/README.md#first-board-run) on
   the same board. Compare `original_means` for each model. To meet both
   goals, Phase 10 must stay within its absolute limit and at or below
   70% of the measured Phase 9 time.
