# Phase 7 · Programmable accelerator for the Tang Nano 20K

The [board package](../../hardware/releases/phase7/README.md) runs four
loadable programs. The new implementation keeps the tested Phase 6 sources
and image separate. See [the TinyNPU study](TINYNPU_COMPARISON.md) for the
original design choices.

## What the device executes

```mermaid
flowchart LR
    H[UART byte frames] --> S[16 KiB command list]
    S --> D[64-bit DMA]
    R[8 MiB SDRAM] <--> P[64-byte burst adapter]
    P <--> D
    D <--> A[Four activation banks]
    D --> W[Two weight banks]
    S --> I[Address generator]
    I --> A
    I --> W
    A --> M[4 positions × 4 channels]
    W --> M
    M --> Q[Sum queue and requantizer]
    Q --> A
    A <--> X[Softmax]
    S --> X
```

The [compiler](../../tools/phase7/compile_fast.py) schedules a linear chain
of supported convolutions, global average pooling and classification.
It loads parameters and tile geometry through direct memory access (DMA).
The host expands first-layer windows in channel, row, column order. All
subsequent activations come from the device. No reference tensor feeds a
later layer during end-to-end inference.

- **Array.** Sixteen cells process four spatial positions and four output
  channels. Each cell accepts two signed 8-bit products in dense mode.
  Depthwise convolution uses one tap per cell and supports strides 1 and 2.
  The address generator holds its state during stalls. The four banks
  serve distinct addresses together and serialize conflicts.
- **Arithmetic.** A queue snapshots the completed sums. The next reduction
  can start while the output pipeline applies corrected bias, scaling,
  rounding and saturation. Each program must prove that the absolute raw
  partial sum fits 21 signed bits. The largest bound was 635,776. The
  largest bound after bias was 2,139,160,573, within signed 32-bit range.
  Local activation tables preserve a separate quantization step.
- **Memory.** The controller serializes DMA and compute. The DMA can commit
  one word and request the next in the same cycle. One source read can
  remain outstanding. Every command waits for pending external writes.
  Weights reload on each new inference. There is no warm model cache across
  launches. The first and later launches use the same scheduled transfers.
- **Probability output.** The device stores 12 or two signed scores. It then
  loads the model's 1 KiB table into dead activation space. It finds the
  maximum, adds the exponentials with 20 fractional bits and divides with
  rounding. Only real classes participate. Probability codes use scale
  1/256 and zero point −128. The host selects the first maximum on ties.

### Interface

Use the [fast recipe](../../hardware/phase7/clock40.tcl) to select the correct
module set. The compatibility sources define alternate modules with the same
interfaces. Compiling every RTL file together would give duplicate definitions.

| Byte address | Purpose |
|---|---|
| `0x0000–0x7fff` | 32 KiB activation storage in four 8 KiB banks |
| `0x8000–0x9fff` | 8 KiB weights in two 4 KiB banks |
| `0xa000`, `0xa800`, `0xb000`, `0xc000` | DMA destinations for coefficients, shifts, activation table and 24-byte tile description |
| `0x410000` | Sequencer launch and status |
| `0x410004` | Read-only `SEQ4` signature |
| `0x410008` | Unsigned little-endian elapsed cycles through probability retirement |
| `0x41000c–0x41001f` | Engine, DMA, overlap, terminal command index and list entry |
| `0x410020`, `0x410024` | `SMX1` signature and elapsed cycles through the committed score write |
| `0x500000–0x503fff` | 1,024 instructions of 16 bytes each |
| `0x800000–0xffffff` | External SDRAM viewed through UART |

Addresses below 64 KiB in this table refer to internal storage. Only the
lower 32 KiB is exposed directly through UART. The fast core requires the
[compiled layout](../../tools/phase7/schedule_report.py). The 64 KiB DMA
address range includes gaps. Use the released lists or validate a new layout.

Each instruction contains four little-endian 32-bit words. The first holds
the opcode and flags. The other three hold arguments. See the
[sequencer](../../rtl/phase7/fast_sequencer.sv) for HALT, DMA, RUN, WAIT,
SCORE_MARK and SOFTMAX. The fast RUN uses PC zero. After completion check
idle, error code, final index and both signatures before trusting either
timestamp. Subtract the checkpoint from the total for the post-score time.
The engine counter includes Softmax. The DMA counter includes final drain.
Legacy STATUS profiling fields cannot replace the sequence counters.
The elapsed clock comes from the image manifest. The serial protocol
cannot distinguish different clock builds of the same hardware.

### Why the compiler matters

| Program | List bytes | Peak activation bytes | Peak weight bytes | DMA bytes per launch |
|---|---:|---:|---:|---:|
| Original KWS | 1,184 | 16,384 | 8,064 | 43,288 |
| Local KWS | 1,328 | 16,384 | 8,064 | 45,592 |
| Original VWW | 4,640 | 29,376 | 8,192 | 171,356 |
| Local VWW | 5,328 | 29,376 | 8,192 | 182,364 |

KWS retains ten intermediate tensors across layer boundaries. It reuses
each 64 × 64 weight matrix across all spatial positions. Writing and
reloading every boundary would raise traffic to 191,256 bytes. The 8 KiB
weight banks cannot hold all four matrices together.

VWW has 7,489,664 multiply-accumulates in the original graph. Exact
channel compaction lowers this to 3,798,827. The compiler propagates the
retained channel indices and verifies the mapping with the integer
reference. A zero filter can produce a nonzero value after bias. The
[mutation tests](../../compiler/test_tflite_int8.py) change one connection
and replace a whole filter to check that compaction adapts.

The first eight VWW convolutions form two groups of four. For each group,
the compiler works backward from a strip of output rows. It keeps the
necessary neighboring rows and computes through all four layers before
storing the strip. The two groups produce 7+7+7+3 and 6+6 rows. This
repeats 190,464 multiply-accumulates. It cuts original VWW traffic from
403,124 to 171,356 bytes. The extra 13,248 bytes of overlapping inputs
and 6,672 bytes of parameter reloads are included. Use `--no-handoff`
to test the previous schedule or `--no-retain` to spill all boundaries.

See the [binary schedule audit](../../hardware/releases/phase7/validation/schedule.json)
for storage limits and per-layer accounting. The
[controlled tile comparison](../../test/phase7/ablation.md) separates the
benefit of overlapping output from the benefit of doubling multipliers.
Those isolated tests predate strip handoff and exclude system overhead.

## Evidence and limits

The registered DMA controls removed a long path from the remaining byte
count to the memory banks. The initial 40.5 MHz trial reached 39.694 MHz
and failed setup. The [released route](../../hardware/releases/phase7/validation/route.json)
reaches **40.896 MHz** at a configured 40.5 MHz. Gowin V1.9.11.03 Education
reports 6,914/10,368 logic slices, 40/46 block memories and 18.5/24 DSP
blocks. Worst setup slack is 0.239 ns. Worst hold slack is 0.316 ns.
Both violation counts are zero. The narrow margin rules out running this
image at 54 MHz.

The 27 MHz input drives one PLL. Both the system and SDRAM clocks use
40.5 MHz. The SDRAM clock has a 10/16-cycle phase shift. The host,
sequencer, controller and array share the system clock. The UART uses
54 clocks per bit at 750,000 baud. The refresh interval is 632 cycles.
The [constraints](../../hardware/phase4_sdram/bist.sdc) specify the input clock
and exempt the reset button, serial transmit and LED paths. Gowin derives
the PLL clocks. The reported frequency covers the system clock. The
shifted output has no separate register-to-register frequency result.
The input clock warning PR1014 concerns generic routing of `sys_clk_d`.
The asynchronous receiver uses two synchronizers. Check reset, PLL lock,
external data phase, refresh and retention on the board. Static timing
alone cannot certify those interfaces.

### Numerical checks

| Software inference after Softmax | Correct | Accuracy | Project goal |
|---|---:|---:|---:|
| Published KWS INT8 | 4,492 / 4,890 | 91.86% | ≥90% |
| Local KWS INT8 | 4,514 / 4,890 | 92.31% | ≥90% |
| Published VWW INT8 | 9,245 / 10,961 | 84.34% | ≥80% |
| Local VWW INT8 | 9,239 / 10,961 | 84.29% | ≥80% |

The [software quality reports](../../hardware/releases/phase7/validation/quality)
use the Speech Commands v2 canonical test set and the complete first 10%
per class of the Silicon Labs VWW training-recipe split. These are research
results. The full sets have not run on the FPGA.

The independent implementation checked 158 intermediate layer results
across the eight peer inputs. All final probabilities matched the published
P7 results for the 21 corresponding trials. TensorFlow Lite 2.16.2 predicted
the same KWS classes on the complete split. VWW had three class differences
and one fewer correct prediction with the FPGA arithmetic. In each case,
changing a single intermediate code by one unit reproduced the interpreter
result. Rounding a half to the nearest even integer in binary32 explains
the observed values. See the [trace investigation](../../hardware/releases/phase7/validation/quality/vww.differences.json).

### Memory sensitivity

The [bridge tests](../../hardware/releases/phase7/validation/bridge.json)
exercise fixed latency and stall seed 6063. They hold the last accepted
write for 41 extra cycles. The separate [burst simulation](../../hardware/releases/phase7/validation/memory.json)
models line fills, write masks, refresh and the actual adapter's final drain.
It is the slowest of the three settings. Each simulation uses a single
launch per input with no discarded warmup. Program changes use the UART
RESET command on the same simulated device. The [fault tests](../../hardware/releases/phase7/validation/recovery.json)
cover an invalid opcode, aborting a delayed read and aborting a blocked
write. RESET clears the score marker. A DMA error can persist in STATUS
until a fresh DMA. Reinitialize after a fault before starting a board run.

The [sensitivity calculation](../../hardware/releases/phase7/validation/comparison.json)
replaces simulated DMA time with the old board's measured time per byte.
It assumes no transfer speed benefit from the faster clock. At the new
traffic volumes, this gives about **4.43 ms KWS and 12.34 ms VWW**. Either
result could change with physical memory behavior. Measurements of power,
sustained execution and same-board speed remain open.

## Reproduction

The three Make targets `p7-check`, `p7-extract` and `p7-replay` operate on
the packaged artifacts. Set `PYTHON="$PWD/.venv/bin/python3"`. The
[manifest](../../hardware/releases/phase7/manifest.json) records the starting
Git revision and individual source hashes. The hashes include the files
added after that revision.

### FPGA build

1. Use the pinned release helper to restore the encrypted Gowin controller.
2. Run a new route. The build script creates a fresh directory under
   `work/phase7/`. Supply `--gowin` if the Gowin IDE directory differs.
3. Review the new timing report and image identity. A fresh route needs its
   own hardware checks.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 tools/phase6/selected_release.py verify
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase7/clock40.tcl
```

The route uses [board pins](../../hardware/phase4_sdram/tiled_host.cst)
and [controller settings](../../hardware/phase4_sdram/README.md).
The diagnostic `overlap.tcl` uses the same fast design at 27 MHz.
The `fast.tcl` experiment uses the older single-transfer DMA.
The `build.tcl` experiment uses an eight-lane compatibility engine.
Only the first two recipes select the complete pipelined candidate.

### Recompile the four programs

These optional steps require the upstream models, the local ONNX and
calibration archive, and the reference inputs. The reproduction environment
used NumPy 2.3.5, ONNX 1.20.0, tflite 2.18.0 and Pillow 12.1.0.

1. Fetch the [frozen model artifacts](../../benchmarks/README.md) at MLCommons
   revision `4addd0fa08d216e20637637874e084895f289da4`.
2. Provide the four local Phase 4 source files. Set `PHASE4` to the archive
   directory containing `kws-logits.onnx`, `vww-logits.onnx` and their
   respective `*-calibration-rebased.json` files. Skip `--source` if those
   files already exist in `work/phase4/`.
3. Recreate the speech and image tensors. Alternatively copy the released
   `inputs/` directory into `work/phase7/inputs/`. For the optional peer
   comparison set `PEER_REPORTS` to the
   [pinned TinyNPU reports](https://github.com/lc-may/tiny_npu/tree/10052ef84931581ac69cb9e91b2f5b489ada8de2/evaluation/npu/reports)
   directory. The check reads the P7 board and U55 public output CSVs.
4. Compile and verify the programs. The schedule audit checks every loaded
   parameter, packed input, live memory range and overlap row.

```sh
.venv/bin/python3 tools/research/fetch_artifacts.py benchmarks/manifests/kws.json work/upstream
.venv/bin/python3 tools/research/fetch_artifacts.py benchmarks/manifests/vww.json work/upstream
.venv/bin/python3 tools/phase7/local_models.py --source "$PHASE4"
.venv/bin/python3 tools/phase7/peer_inputs.py
.venv/bin/python3 tools/phase7/reference.py --reports "$PEER_REPORTS"
.venv/bin/python3 tools/phase7/compile_fast.py --all-inputs --output work/phase7/chained
.venv/bin/python3 tools/phase7/schedule_report.py --programs work/phase7/chained --output work/phase7/chained-schedule.json
.venv/bin/python3 tools/phase7/pack_input.py verify --programs work/phase7/chained --report work/phase7/chained-packing.json
```

For new inputs call [pack_input](../../tools/phase7/pack_input.py) on already
quantized bytes. The original models expect channels last. The local models
use the selected Phase 6 fixture layout. Keep the program and payload fixed.
Write the packed bytes at external offset zero before every launch.

### Tests with model sources

```sh
.venv/bin/python3 -m pytest -q compiler/test_tflite_int8.py test/phase7
.venv/bin/python3 test/phase7/test_fast_program.py --rtl
.venv/bin/python3 test/phase7/test_softmax.py --rtl
.venv/bin/python3 test/phase7/run_array.py
.venv/bin/python3 tools/phase7/tile_replay.py
.venv/bin/python3 test/phase7/run_ablation.py
.venv/bin/python3 test/phase7/run_layers.py
.venv/bin/python3 test/phase7/run_recovery.py --fixture work/phase7/chained/original-kws-pinned
```

The [layer check](../../hardware/releases/phase7/validation/layers.json)
observes the actual engine output before and after the activation map.
It checks each bank address, write mask and byte against the independent
integer model. All 358 tiles and 1,829,912 write bytes passed. The
[trace archive](../../hardware/releases/phase7/validation/tensors.zip)
contains the matching data in manifest order. For each tile read the
20-byte live descriptor, then the scalar bytes and bank-write bytes.
The trace rows give both lengths. See the
[array tests](../../test/phase7/array.md) and
[SDRAM tests](../../test/phase7/memory.md) for the separate test boundaries.

For the software accuracy checks set `QUALITY` to the directory containing
the pinned `kws.accuracy.npz` and `vww.accuracy.npz` partitions. Follow
the [benchmark recipes](../../benchmarks/README.md) to prepare them. Each
run checks the dataset, labels, sample identifiers and every feature hash.
Set `TF_PYTHON` to the interpreter in the TensorFlow 2.16.2 environment.

```sh
.venv/bin/python3 tools/phase7/quality.py --npz-dir "$QUALITY"
.venv/bin/python3 tools/phase7/local_quality.py --npz-dir "$QUALITY"
"$TF_PYTHON" tools/phase7/compare_tflite.py --npz-dir "$QUALITY"
"$TF_PYTHON" tools/phase7/investigate.py --npz-dir "$QUALITY"
```

### Serial interface

A separate loopback test checks each of the 256 possible byte values at
both clock divisors. It also checks every transmitted bit and the start
and stop bit lengths. This test passed in Icarus Verilog. It does not model
oscillator drift or the board's USB bridge.

```sh
mkdir -p work/phase7
iverilog -g2012 -s phase7_serial -o work/phase7/serial.vvp \
  test/phase7/serial.sv rtl/v2/uart_tx.sv rtl/v2/uart_rx.sv
vvp work/phase7/serial.vvp
```

### Rebuild the evidence package

Keep release artifacts separate from new test results. Run the model,
quality, control, layer, recovery and array checks first. Save a copy of
the Phase 6 native report in `work/phase7/control.json`. Set `BUILD40`
and `BUILD27` to the directories printed by the candidate and diagnostic
routes. The following commands generate the three memory reports and a
package in a new folder.

```sh
.venv/bin/python3 tools/phase7/simulate_bridge.py --fast \
  --fixtures work/phase7/chained --output work/phase7/chained-bridge
.venv/bin/python3 test/phase7/run_memory.py --clock-hz 40500000 \
  --fixtures work/phase7/chained/manifest.json --output work/phase7/chained-405
.venv/bin/python3 test/phase7/run_memory.py --clock-hz 27000000 \
  --fixtures work/phase7/chained/manifest.json --output work/phase7/chained-27
.venv/bin/python3 tools/phase7/bundle.py --route "$BUILD40" \
  --diagnostic "$BUILD27" --output work/phase7/new-package
```
