# Phase 16 · General scheduling on Tang Nano 20K

The compiler runs six sequential INT8 classifiers on the same 72 MHz Phase 14 image.
All four matched latency comparisons meet the 1% limit. Phase 15 remains slightly faster on both original models.
The numbers below come from register-transfer level (RTL) simulation. Physical measurements and MLPerf submissions are still pending.

## Matched regression

The control is the [Phase 15 release](../phase15/README.md) at revision `c846870`.
The [regression report](validation/regression.json) uses the same five keyword spotting (KWS) inputs and three visual wake words (VWW) inputs.
The score time ends at the checkpoint. Total time includes hardware Softmax and the final write drain.
Host preprocessing, model upload, serial transfers and host processing are outside both measurements.

| Case | Phase 15 cycles | Phase 16 cycles | Maximum | Mean score ms | Mean total ms | Change |
|---|---:|---:|---:|---:|---:|---:|
| KWS cold | 150,453 | 150,581 | 151,957 | 0.408406 | 0.418281 | +0.085% |
| KWS warm | 145,261 | 145,389 | 146,713 | 0.397942 | 0.403858 | +0.088% |
| VWW cold | 198,582 | 199,654 | 200,567 | 0.918657 | 0.924324 | +0.540% |
| VWW warm | 198,386 | 198,693 | 200,369 | 0.918167 | 0.919875 | +0.155% |

Each gate uses integer sums over the same ordered inputs, with `100 * new <= 101 * old`.
The historical client resets the command interface and uploads each fixture again.
The warm sequence first primes the device. Priming, local controls and stress inputs do not enter the gate.
All four results use the default compiler with no tuning.

## Run it

Run the commands from the repository root. Use the project Python environment with NumPy, ONNX, TFLite and FlatBuffers.
The simulator also needs Verilator and a C++ toolchain. The first command fetches missing pinned MLCommons checkpoints.
The eight historical inputs come from the checked Phase 7 archive.

```sh
make PYTHON=.venv/bin/python3 p16-prepare
make PYTHON=.venv/bin/python3 p16-check p16-extract
make PYTHON=.venv/bin/python3 p16-replay
```

* `p16-check` rebuilds all programs, checks hashes, verifies evidence and runs unit and fault tests.
* `p16-extract` writes the verified image, command streams, payloads and checked fixtures to `work/phase16/release/`.
* `p16-replay` repeats the matched cold and warm RTL comparison and checks exact counters and trace hashes.
* `p16-simulate` reruns the six model studies, tuning, the residual probe and the matched replay. This longer test requires the extra inputs below.

Compile any supported model without a simulator. The first example generates all three programs and selects a six-input schedule.
The second command accepts raw signed bytes in batch, height, width, channel order (NHWC).
Use a new output folder for each run. Without `--simulate` or `--port`, the run command checks the package offline.

```sh
.venv/bin/python3 -m tools.phase16.compile benchmarks/phase16/sonar/model.tflite \
  --runs 6 --out work/phase16/example
.venv/bin/python3 -m tools.phase16.run model.tflite first.bin second.bin \
  --out work/phase16/new-run --simulate
```

Use `--runs stream` to minimize steady-state cost. The default is one input.
The compiler can also take `--calibration calibration.npz --budget 3`.
The NPZ must contain an INT8 `inputs` batch with the model input dimensions.
Use distinct calibration inputs and keep evaluation data separate.
The compiler saves `default/` before invoking the simulator. It checks output bytes before ranking candidates.
The `tuned/` manifest retains the measured decision under `search.decision`. Missing calibration leaves the default usable.
Compile time and tuning time go in a separate runtime file.

## Compiler contract

1. [Import](../../../compiler/phase16/importer.py) one fixed batch of signed INT8 data. Validate tensor shapes, operator versions, quantization, weights and bias scales.
2. [Lower](../../../compiler/phase16/lower.py) sequential graphs. Supported operators include an input convolution, 3×3 depthwise and 1×1 convolutions, global average pooling, reshape, a fully connected classifier and terminal Softmax. Every intermediate result stays on the device.
3. Fold constant channels only when all possible inputs give the same code. Eliminate unused columns and encode any surviving contribution in the bias. Apply compact input layouts only for compatible geometry.
4. [Search](../../../compiler/phase16/scheduler.py) placements and legal row cuts. Keep up to 32 candidates per step plus fallback schedules. Move weight suffixes earlier only when the same parameter page preserves those bytes. The cost estimate includes compute, transfer overlap, launch, refresh, and output costs. Sparse activity uses fixed assumptions.
5. Compare repeated cold launches with one priming inference plus the remaining warm launches. Every new session starts with cold or prime. Each warm launch restores retained weights and protects the lookup table and constant padding.
6. [Emit](../../../compiler/phase16/emit.py) a shared payload and three programs. [Decode](../../../compiler/phase16/verify.py) them from unknown memory. Check the 32 KiB activation arena, two 8 KiB weight and 2 KiB coefficient pages, 4 KiB commands, 8 MiB external memory, score writes and Softmax ordering.
7. [Check observed outputs](../../../compiler/phase16/trace.py) against an [independent integer reference](../../../compiler/phase16/reference.py). Compare live codes in both RTL output streams, including overlapping rows. Report padding separately.

The image implements Softmax for 2 and 12 classes. For 10 classes the device stores ten scores. The client computes Q20 Softmax on the host.
The simulator checks the two valid bytes in the last beat and checks adjacent guard bytes.
The compiler supports a limited set of layouts. It can reject a model that a wider search or a different mapping might fit.
A successful compile alone does not establish correctness on an untested model. Run the RTL check on representative inputs.

## What generalized

The [data notes](../../../benchmarks/phase16/README.md) include model provenance, training, licenses and partition rules.
The [initial freeze](freeze.json) records the compiler and development program hashes.
The [first attempts](first_attempt.json) preserve the two reserved results. Pendigits passed immediately.
Ionosphere failed its first cold test. At pixel 3 of its depthwise layer, the expected code was −37 and the device returned −13.
The right neighbor needed a bank sum of eight. The three-bit adder in `compact_issue.sv` wrapped to zero.
The compiler now swaps spatial axes and transposes depthwise kernels when the unsafe row geometry occurs.
It rejects a graph if both orientations have that hazard. No RTL changed.
The other five models kept byte-identical programs and payloads. Ionosphere now counts as a repaired case.
A new test of unseen architectures needs new reserved models.

Each final pilot ran 32 different evaluation inputs and one random stress input.
The device received one payload, one real priming input, one switch to warm code and 32 further inputs.
All 198 launches matched the integer reference at every live layer output. The mean below excludes stress and includes the first inference.

| Model | Device output | Mean cycles | Correct top class under device arithmetic | LiteRT correct |
|---|---|---:|---:|---:|
| [KWS](validation/kws-pilot.json) | Probabilities | 29,162 | 35/36 | 35/36 |
| [VWW](validation/vww-pilot.json) | Probabilities | 66,320 | 29/36 | 30/36 |
| [Sonar](validation/sonar-pilot.json) | Probabilities | 1,488 | 44/52 | 44/52 |
| [Optdigits](validation/optdigits-pilot.json) | Scores | 4,685 | 1,768/1,797 | 1,768/1,797 |
| [Ionosphere](validation/ionosphere-pilot.json) | Probabilities | 1,474 | 79/88 | 79/88 |
| [Pendigits](validation/pendigits-pilot.json) | Scores | 1,587 | 3,459/3,498 | 3,459/3,498 |

The accuracy columns use software over the labeled partitions. KWS and VWW use small, balanced samples.
They cannot establish full MLPerf accuracy. The [LiteRT comparison](validation/litert.json) found agreement on 5,506 of 5,507 top classes.
Probability vectors differed on 237 examples. On VWW image `000000411817.jpg`, the decision differed before Softmax.
The fixed-point arithmetic and LiteRT use different rounding. Preserve both results when reporting accuracy.

The [residual probe](validation/join-residual.json) tests two adjacent, equally quantized pooled vectors.
A 1×1 convolution with two identity matrices implements their sum with saturation. Four RTL tests passed.
The importer still rejects general residual graphs. The probe does not allocate branches or prove arbitrary skip connections.

## Scheduling evidence

For each model the study uses two changing inputs. It measures a 24-input retained session and takes its 1, 2, 6 and 24 input prefixes.
The cold comparison repeats one measured reset cost per distinct input. The stream average drops the first call.
All 24 finite decisions selected a faster or tied protocol. Pendigits stayed cold at two inputs and switched to reuse at six.
These results describe the tested sequences. A different input mix can change the break-even point.

The table gives total device cycles for two inputs using each policy's selected protocol.
The first policy alternates pages. The second permits early partial loads. The third also searches row cuts.

| Study | Double buffer | Prefetch | Full search |
|---|---:|---:|---:|
| [KWS](validation/kws-study.json) | 59,851 | 59,110 | 59,110 |
| [VWW](validation/vww-study.json) | 136,459 | 134,704 | 133,147 |
| [Sonar](validation/sonar-study.json) | 3,367 | 3,336 | 3,336 |
| [Optdigits](validation/optdigits-study.json) | 9,505 | 9,461 | 9,461 |
| [Ionosphere](validation/ionosphere-study.json) | 3,297 | 3,289 | 3,289 |
| [Pendigits](validation/pendigits-study.json) | 3,241 | 3,238 | 3,238 |

VWW benefits from two 4+2 row splits. With fixed cuts and placement, [disabling prefetch](validation/vww-no-stage.json)
increased two cold launches from 133,373 to 139,870 cycles. KWS gains primarily from reusing weights across calls.
The policy ranking lost three cycles on Pendigits. The optional tuner tested two or three candidates on two calibration inputs.
Every model retained its default. The cost estimates can be optimistic, especially under delayed memory.
For one delayed VWW call the model predicted 65,420 cycles and simulation measured 73,198.
Use the cycle reports for latency claims. The estimate only guides search.

## Reproduce the extended studies

```sh
.venv/bin/python3 -m tools.phase16.original_examples
make PYTHON=.venv/bin/python3 p16-simulate
.venv/bin/python3 -m tools.phase16.compare_litert --output work/phase16/litert.json
```

The first command downloads the pinned extra examples. The LiteRT comparison separately needs `ai-edge-litert`.
The [manifest](manifest.json) binds the sources, image, compiled fixtures and reports.
Generated files and simulation builds stay under `work/phase16/`.

## Board handoff

1. Run `make p16-extract`. Load the verified `work/phase16/release/ushqyn.fs` with the Phase 14 board procedure.
2. Check the planned session offline with the example below.
3. Add `--port DEVICE --output NEW_FILE.json` to open the serial link. The client checks the device, reads back uploads and poisons output bytes before each call.
4. On a fault, reset or model change, start a new session. Verify class codes before comparing device counters.
5. Record UART and host work separately. Power and energy require physical measurements.

```sh
D=work/phase16/release/kws
.venv/bin/python3 -m tools.phase16.board --session "$D/prime/0" "$D/warm/1" "$D/warm/2"
```
