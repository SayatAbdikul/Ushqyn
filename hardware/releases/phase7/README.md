# Ushqyn for the Tang Nano 20K · Phase 7

**Ready for the first board test.** One programmable FPGA image runs the
original MLPerf Tiny keyword spotting (KWS) and visual wake words (VWW) models.
It also runs both locally quantized models. The compiler changes the loaded
instructions and parameters. It requires no FPGA rebuild between these programs.

The image passed routing and simulation. **Physical performance remains unknown.**
Keep the [tested Phase 6 image](../phase6/selected/README.md) for recovery.

## Results

These times include on-device transfers, classification, hardware Softmax
and the final probability write. Each row uses the peer's original logical
inputs. The [TinyNPU P7 board log](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/evaluation/npu/reports/npu_p7_board.csv)
contains 15 KWS trials and six VWW trials at 54 MHz. Ushqyn times below use
the [memory controller simulation](validation/memory.json) at 40.5 MHz.

| Original model | TinyNPU board mean | 10% target | Ushqyn scores | Ushqyn probabilities | Projected reduction |
|---|---:|---:|---:|---:|---:|
| KWS, five clips | 6.163 ms | ≤5.546 ms | 3.648 ms | 3.678 ms | 40.3% |
| VWW, three images | 17.514 ms | ≤15.762 ms | 9.269 ms | 9.294 ms | 46.9% |

The [comparison](validation/comparison.json) also reports both abstract
memory settings, the slowest input and a separate historical transfer estimate.
The simulation uses the real burst adapter and refresh scheduler. A test
model replaces the vendor controller at its command interface. Physical
memory timing and serial bit sampling still need board tests.

Both device timers exclude host preparation, packing, uploading and readback.
Ushqyn packs first-layer windows on the host. Its inputs occupy 5,120 and
64,512 bytes. TinyNPU transfers 600 and 36,864 bytes. This difference matters
for end-to-end latency. [Host packing times](validation/packing.json) exclude
upload. The [design notes](../../../docs/research/PHASE_7.md) explain the
comparison, the software accuracy results and the remaining risks.

## Run without a board

Use Python 3.11 or newer and NumPy. The tested environment used Python
3.13.7 and NumPy 2.3.5. Replay also needs Verilator 5.044, Make and a C++17
compiler. Run from the repository root.

```sh
.venv/bin/python3 tools/phase7/release.py verify
.venv/bin/python3 tools/phase7/release.py materialize
.venv/bin/python3 tools/phase7/release.py replay
```

1. Verify the [source and artifact hashes](manifest.json), timing, quality
   thresholds, all program records and both latency limits.
2. Extract the [image](ushqyn.fs.gz) and [test programs](programs.zip) under
   `work/phase7/release/`. Existing files must have the expected bytes.
3. Run the offline host checks in a fresh replay directory. Simulate 14 inputs
   at fixed latency, at stall seed 6063 and with the burst adapter. Compare
   every trace against the saved results. The command prints the output path.

The archive contains 14 sets of commands, input bytes, parameters, Softmax
tables, tile descriptions, expected scores and probabilities. It also contains
the eight logical peer inputs. The other six tests cover both original
stress cases and four local fixtures. These commands require no network,
trained model files, programmer, physical board or Gowin installation.

The [clean checkout replay](validation/relocation.json) matched all 42
simulation records. Recompilation from the recovered model sources also
matched every packaged program file and the schedule audit.

## Diagnostic clock

The [27 MHz diagnostic image](ushqyn-27.fs.gz) runs the same programs.
Use it to isolate clock and memory issues. Its [route](validation/route-27.json)
passed at 27 MHz. The simulated means are 5.521 ms for KWS and 13.956 ms
for VWW. The KWS margin is small. The [historical memory estimate](validation/comparison-27.json)
puts KWS above the target at this clock.

To test this image, load `work/phase7/release/ushqyn-27.fs`. Use that path
with `--bitstream`, select `--timer-hz 27000000` and choose a separate
output directory. Both images use 750,000 baud. Neither has been tested
on the board.

## First board session

1. Confirm the Tang Nano 20K has a GW2AR-LV18QN88C8/I7 revision C and a 27 MHz
   oscillator. Check the serial port and keep the Phase 6 control available.
2. Verify and materialize the package above. Install pySerial 3.5 in the host
   environment. Use volatile SRAM programming for initial checks.
3. Load `work/phase7/release/ushqyn.fs` once with the board programmer.
   Wait for memory initialization. The image hash identifies the host file.
   The UART protocol cannot verify which image is active.
4. Set `PORT` to the board UART device. Run the following command once per
   session. Use a new output directory each time.

```sh
.venv/bin/python3 tools/phase7/board.py --fast --run --port "$PORT" \
  --release hardware/releases/phase7/manifest.json \
  --bitstream work/phase7/release/ushqyn.fs --timer-hz 40500000 \
  --fixtures work/phase7/release/programs --check-ram --repeats 10 \
  --output work/phase7/board-session-1
```

5. Check the memory test first. It writes five scratch regions, crosses
   64-byte lines, tests partial writes and waits 80 ms before reading.
   Any mismatch stops execution. Complete the [full memory diagnostics](../../phase4_sdram/README.md)
   before endurance testing. Repeat at the candidate clock when testing the memory interface.
6. Inspect `summary.json` and `executions.jsonl`. The runner verifies payload
   and program readback. It checks one warmup and ten timed launches per
   non-stress input. See `original_means` for the two comparisons against
   the published reference. Each stress input runs once. Stop on initialization,
   refresh, UART, result or timer errors. After an ambiguous launch, inspect
   the status and reinitialize the board before resuming.
7. Repeat over three independent sessions. Alternate with TinyNPU on the same
   board where available. Use equal input weights, clocks recorded for each
   design, identical warmup counts and matching probability outputs. Require
   a ratio of mean total device times ≤0.90 separately for each original model.
8. Run 10,000 alternating jobs without a device reset before reporting endurance.
   Record all failures. Verify quality on the declared data and use the
   [MLCommons rules](https://github.com/mlcommons/tiny/blob/master/benchmark/MLPerfTiny_Rules.adoc)
   before making an official benchmark claim.

Third-party model, input and vendor terms still apply. See the
[project license notes](../../../README.md#license).
