# Phase 15 compiler for the Tang Nano 20K

Phase 15 runs on the [unchanged Phase 14 image](../phase14/README.md)
at 72 MHz. The [compiler](../../../tools/phase15/programs.py) generates
programs for single inferences and sequences of inputs to the same model.
The original VWW model meets the mean 0.920 ms goal in both modes.
Repeated KWS inference misses 0.400 ms by 3.50 µs. Both stretch goals remain open.

## Simulated device latency

| Measurement | Keyword spotting (KWS) | Visual wake words (VWW) |
|---|---:|---:|
| Phase 14 independent control | 0.422383 ms | 0.943199 ms |
| Phase 15 cold | 0.417925 ms | 0.919361 ms |
| Cold reduction | 1.06% | 2.53% |
| Phase 14 repeated control | 0.422392 ms | 0.943231 ms |
| Phase 15 priming run, pinned input | 0.424542 ms | 0.923875 ms |
| Phase 15 repeated, through score write | 0.397586 ms | 0.916745 ms |
| **Phase 15 repeated, through final write** | **0.403503 ms** | **0.918454 ms** |
| Repeated reduction | 4.47% | 2.63% |
| Slowest ordinary repeated input | 0.410083 ms | 0.921917 ms |
| Repeated with extra memory delays | 0.410064 ms | 0.995583 ms |
| Goal | 0.400 ms | 0.920 ms |
| Stretch | 0.395 ms | 0.900 ms |

The [comparison](validation/comparison.json) gives equal weight to five
original KWS inputs and three original VWW inputs. Local models, stress
cases and priming runs are excluded from the means. One VWW input exceeds
0.920 ms in each mode. The result is sensitive to input data and memory delays.

The device timer starts at sequence launch. It includes input and parameter
transfers, all compute layers, the score write, hardware Softmax and the
final probability write until external memory drains. The timer excludes
host input packing, serial transfers and readback. The priming run includes
the initial table and parameter loads. Each subsequent run includes the
work to prepare the next one. The repeated control uses the same input
order and priming pass. This changes memory refresh timing slightly.

These figures come from simulation. Board latency, energy and full validation
accuracy are pending. This short test does not establish an MLPerf Tiny result.

### Remaining work per repeated inference

| Mean cycles at 72 MHz | KWS | VWW |
|---|---:|---:|
| Engine including Softmax | 28,395.2 | 65,292.7 |
| Transfers outside computation | 582.0 | 665.0 |
| Other control | 75.0 | 171.0 |
| **Total** | **29,052.2** | **66,128.7** |
| Goal budget | 28,800 | 66,240 |
| Stretch budget | 28,440 | 64,800 |

KWS needs another 252.2 cycles on average to reach its goal. The stretch
budget leaves 44.8 cycles beyond the current engine count. The warm program
still reads 848 input bytes and 480 initial coefficient bytes before its
first launch. At four bytes per clock these two transfers alone need at
least 332 clocks. For VWW the engine counter includes stalls for incoming
image data. Reducing those waits can also reduce the engine count.

## Compiler changes

- [KWS](../../../tools/phase15/kws.py) issues 63 pixel pairs for 125 valid
  positions in each of five sparse layers. This removes ten padding positions.
  The downstream operations mask unused slots. Repeated runs keep the last
  80 fixed padding bytes in a reserved input region.
- [VWW](../../../tools/phase15/vww.py) splits two depthwise convolutions
  into four-row and two-row parts. Each launch switches the weight bank.
  This lets earlier transfers fill unused space with weights for later
  pointwise operations. The compiler checks the bank contents before use.
  Five always-zero inputs also allow it to omit 320 weight bytes.
- The compiler bounds one depthwise channel over the full signed 8-bit
  input range. It always produces −122. The next bias absorbs this constant.
  Together with three padding channels, this reduces a 20-channel
  intermediate tensor to 16 channels.
- The cold VWW program runs the lower image strip first. It keeps a shared
  row in circular activation memory. The repeated program uses a different
  layout to reserve 1 KiB for the Softmax table.
- Both programs align the table and the result writes to memory boundaries.
  Descriptor transfers and score stores already wait for the engine.
  The compiler removes redundant waits and keeps both output checkpoints.
- A priming run fills the Softmax table and prepares the next first layer
  during pooling and classification. The following warm runs continue
  this prefetch. Both modes use the same weights and original inputs.
  Local models retain the Phase 14 programs.

## Reproduction

Run from the repository root with the project Python environment active.

```sh
make p15-check
make p15-extract
make p15-replay
```

The check verifies the Phase 14 image, rebuilds all three program sets,
checks the [manifest](manifest.json) and runs the Phase 15 unit tests.
Extraction places the image and programs in `work/phase15/release`.
Replay uses Verilator to reproduce the saved results. The memory tests
can reuse matching simulator binaries after checking their hashes.

- [Normal memory](validation/memory.json) and [delayed memory](validation/slow.json)
  each cover 52 launches. These include matched controls, independent runs,
  priming runs, warm runs and stress cases. Each run checks the scores
  and probabilities byte for byte. The delayed controller adds 80 clocks
  per activation command and 10 per refresh.
- [Intermediate results](validation/layers.json) cover 22 optimized executions
  and 462 tile launches. The observer uses stall seed 6063. It checks
  raw outputs and memory writes against the released trace, accounting
  for padding, removed channels and changed strip order.
- `make p15-simulate` builds a new candidate under `work/phase15/run`.
  The separate `p15-goals` and `p15-stretch` checks require both warm
  means to meet their respective limits. Both checks fail on this release.

## Board test

1. Run `make p15-extract`.
2. Load `work/phase15/release/ushqyn.fs` into volatile memory on the
   GW2AR-LV18QN88C8/I7 revision C. This file is byte-identical to Phase 14.
3. Install pySerial and set `PORT` to the board's serial device.
4. Start a new measurement directory with the Phase 15 client.

```sh
.venv/bin/python3 tools/phase15/board.py --run --port "$PORT" \
  --repeats 10 --output work/phase15/board-session-1
```

5. Inspect `summary.json` and `executions.jsonl`. The client checks the
   image on disk and device capabilities. It cannot identify the active
   bitstream on the board.

The client tests cold runs first. For repeated runs, it primes each model
once and replaces only the command list. It checks every input, score and
probability vector. A reset, model switch, failed launch or interrupted
transaction invalidates retained state. Start a fresh session after any
external reset or interruption. Never launch a warm program on its own.
