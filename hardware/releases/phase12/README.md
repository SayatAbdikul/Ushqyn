# Phase 12 board test package for the Tang Nano 20K

The full image passes internal FPGA timing at 75 MHz. Both models run faster
than Phase 11 in simulation. Both miss the absolute and 50% latency targets.
The 75 MHz image has almost no timing margin. The package includes a
67.5 MHz fallback. Board tests, full dataset evaluation and power measurements
are pending. These development measurements do not establish an MLPerf result.

## Device latency

| Original models | Keyword spotting | Visual wake words |
|---|---:|---:|
| Phase 11 total | 0.7453 ms | 1.5731 ms |
| Phase 12 score write complete | 0.5218 ms | 1.2037 ms |
| **Phase 12 total** | **0.5320 ms** | **1.2099 ms** |
| Reduction from Phase 11 | 28.61% | 23.09% |
| 67.5 MHz fallback total | 0.5912 ms | 1.3443 ms |
| Absolute target | 0.4000 ms | 0.8500 ms |
| Limit for 50% reduction | 0.3726 ms | 0.7866 ms |
| Slowest normal case | 0.5406 ms | 1.2099 ms |
| Mean with extra memory delays | 0.5571 ms | 1.3388 ms |

The [75 MHz comparison](validation/comparison.json) and
[67.5 MHz comparison](fallback/validation/comparison.json) use five original KWS inputs
and three original VWW inputs. They weight each input equally. The means exclude
the local models and stress cases. The [standard memory run](validation/memory.json)
and [delayed run](validation/slow.json) check the same work. The delayed case
adds 80 clocks to each activation acknowledgment and 10 to each refresh acknowledgment.

Timing starts at sequence launch. It includes input and parameter loads from
SDRAM, computation, the score write, the hardware Softmax table load,
Softmax and the last probability write through memory drain. It excludes
host packing, serial upload and readback. The clock is common to compute,
control and the memory interface. No result assumes an independent faster engine.

| Mean cycles | KWS | VWW |
|---|---:|---:|
| Engine and Softmax | 36,848.6 | 77,581.0 |
| Transfers outside compute | 2,905.6 | 12,819.0 |
| Other control | 147.0 | 339.0 |
| Total | 39,901.2 | 90,739.0 |
| Budget for the absolute target | 30,000 | 63,750 |
| Budget for the stretch target | 27,947.4 | 58,992.0 |

At 75 MHz, the absolute targets require 9,901.2 fewer cycles per KWS input
and 26,989 fewer cycles per VWW input on average. The engine alone exceeds
both budgets. At unchanged cycle counts, KWS would need 99.8 MHz and VWW
would need 106.8 MHz. These estimates ignore changes in refresh timing.

### Where the engine spends its time

| Mean cycles at 75 MHz | KWS | VWW |
|---|---:|---:|
| First convolution | 5,139 | 8,102 |
| Depthwise convolution | 8,288 | 23,026 |
| Pointwise convolution | 22,461.6 | 46,324 |
| Pooling and classifier | 598 | 67 |
| Hardware Softmax | 362 | 62 |

To reproduce the breakdown, run the simulation in a fresh directory.

```sh
.venv/bin/python3 tools/phase12/release.py simulate --work work/phase12/profile
```

In that directory, match `layers/runs.tiles` to `programs/manifest.json`
and each program's `tiles.json` in order. Sum `engine_cycles` for each
category per input. Average the sums over the inputs listed in the
comparison. Layer 1 is the first convolution. The last two
tiles are pooling and classification. Of the remaining tiles, mode 1 is
depthwise and mode 0 is pointwise. The difference between the engine total
in the memory run and the tile sum is the Softmax time.

KWS spends most of its compute time on four pointwise layers. Pairing two
pixels saves weight reads, but one nonzero value keeps the pair active.
A future design could compact the two pixels independently. It would
need additional weight bandwidth. In VWW, tiles 2 and 6 (counting from
zero) account for 4,692 of the 4,695 pipeline wait cycles. They both
consume eight channels per pixel. Even eliminating all these waits would
leave a gap of over 22,000 cycles. The larger pointwise tiles 10 and 14
take another 17,894 cycles with no pipeline waits. They need fewer
operations or higher compute throughput.

## Hardware and compiler

Use the [Phase 12 compiler](../../../tools/phase12/programs.py) and
[input packer](../../../tools/phase12/layout.py) with this image.
Earlier descriptors do not contain the geometry fields.

- The [sparse path](../../../rtl/phase12/sparse.sv) uses two pixels, eight
  output channels and four input channels per clock. Each of four queues
  holds a channel index and two activations. It skips the channel only if
  both values equal the quantized zero point. The compiler adjusts the bias,
  checks the accumulator range and interleaves weights for four independent
  64-bit reads. The existing 64 multipliers and four output lanes serve both
  modes. The original KWS pointwise layers now need about 22,322 issue
  beats on average, down from 32,768. The gain depends on the input.
- The [engine](../../../rtl/phase12/fast_engine.sv) pairs temporal neighbors
  inside 32-pixel blocks. A depthwise write permutes the pixels. The sparse
  write restores the original layout. Descriptor byte 19 selects the two
  operations with bits 6 and 7. Bytes 20 through 23 hold the output pixel
  count and precomputed address products. A one-entry buffer lets the
  address generator advance while the banks replay a conflicting read.
- VWW packs four windows into two vectors per image row. The hardware
  assembles the remaining RGB values from neighboring pixels and shares
  the bottom row with the next window. Input transfers fall from 47,904 to
  38,336 bytes including the boundary between strips. The compiler reverses
  the packing and verifies the complete Phase 11 input.
- Early VWW [depthwise layers](../../../tools/phase12/depthwise.py)
  save the previous block edge. A stride-one block takes four beats.
  Stride two takes nine beats on the first block of a row and six on later
  blocks. These changes save 7,824 beats.
- The compiler [proves constant outputs](../../../tools/phase12/trim.py)
  for 232 channels in the original VWW classifier chain. It retains 24
  channels for four-wide alignment and folds the omitted contributions
  into the classifier bias. It also transfers a 2,640-byte weight suffix
  two tiles early into unused space in the same alternating memory page.
- The [output shifter](../../../rtl/phase12/post.sv) summarizes high bytes
  for saturation, and keeps a 16-bit path for the remaining shift.
  The serial interface shares one buffer between requests and responses.

## Evidence

The [route](validation/route.json) uses 8,912 of 10,368 logic slices,
46 of 46 block RAMs and 24 of 24 DSP blocks. The
[timing report](validation/timing.html.gz) gives 75.001 MHz with zero setup
and hold violations. The reported setup slack rounds to 0.000 ns.
The [fallback route](fallback/validation/route.json) reaches 67.730 MHz
for a 67.5 MHz clock. We ran the memory, control, delay and serial client
tests separately at each clock. Both images use the same compute logic
and compiled programs. The [log](validation/build.log.gz) reports PR1014 for
generic input clock routing. Check PLL lock and physical memory operation
on the board. Recheck timing after any change to placement or routing.

The [layer monitor](validation/layers.json) checked 286 tiles and
1,757,464 written bytes. It reconstructs the original channel order and
constant suffix before comparing against the frozen integer reference.
All 14 cases match the score and probability bytes. The [control run](validation/control.json)
limits reads to a single line. The [bridge](validation/bridge.json),
[recovery](validation/recovery.json) and [diagnostic](validation/diagnostics.json)
runs check stalls, aborts, recovery, arithmetic corner cases, memory boundaries
and the serial board client.

## Offline use

Run from the repository root with Python and NumPy. The hardware tests and
replay also use Verilator, Make and a C++ compiler.

```sh
make p12-check PYTHON="$PWD/.venv/bin/python3"
make p12-extract PYTHON="$PWD/.venv/bin/python3"
make p12-replay PYTHON="$PWD/.venv/bin/python3"
```

The first command checks both manifests, reference outputs, timing and
improvement over Phase 11. It also runs the Phase 12 unit tests.
The second extracts each image and its programs. The third runs all seven
simulation jobs again at 75 MHz and checks their results. To repeat the
simulation at 67.5 MHz, run
`.venv/bin/python3 tools/phase12/release.py replay --fallback`.

Both performance checks below return a failure for this image.

```sh
.venv/bin/python3 tools/phase12/release.py check --require-goals
.venv/bin/python3 tools/phase12/release.py check --require-stretch
```

For a new route, use the matching Gowin controller and device files.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase12/clock75.tcl
```

Use `hardware/phase12/pipeline.tcl` for a new 67.5 MHz route. The
[primary manifest](manifest.json) and [fallback manifest](fallback/manifest.json)
identify the source files, clocks and bitstream hashes for the packaged builds.

## First board run

1. Run the offline extraction command.
2. Load `work/phase12/release/ushqyn.fs` into volatile memory on the
   GW2AR-LV18QN88C8/I7 revision C. The runner verifies the file hash.
   It cannot identify the image loaded on the device.
3. Install pySerial and set `PORT` to the board's serial device.
4. Run the client at 750,000 baud with a new output directory.

```sh
.venv/bin/python3 tools/phase12/board.py --run --port "$PORT" \
  --repeats 10 --output work/phase12/board-session-1
```

5. Inspect `summary.json` and `executions.jsonl`. The preflight writes test
   patterns to SDRAM and activation memory. It checks the transfer and the
   three bytes after it.
6. Repeat the [Phase 11 board run](../phase11/README.md#first-board-run)
   on the same device. Compare both the score checkpoint and the total latency.

### Fallback at 67.5 MHz

If the 75 MHz image is unstable, load
`work/phase12/fallback/release/ushqyn.fs` and repeat the test.
Use `--fallback` only with this image. The client uses the selected clock
to convert cycle counts to milliseconds.

```sh
.venv/bin/python3 tools/phase12/board.py --fallback --run --port "$PORT" \
  --repeats 10 --output work/phase12/board-fallback-1
```
