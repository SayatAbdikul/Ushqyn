# Phase 8 · Tang Nano 20K latency test package

The 54 MHz build clears the 30% device latency goal on both original models
in simulation. The FPGA image has passed static timing. Physical testing is pending.

| Original model | Phase 7 at 40.5 MHz | Phase 8 at 40.5 MHz | Phase 8 at 54 MHz | Reduction vs Phase 7 |
|---|---:|---:|---:|---:|
| Keyword spotting (KWS) | 3.678 ms | 2.967 ms | **2.225 ms** | **39.52%** |
| Visual wake words (VWW) | 9.294 ms | 6.998 ms | **5.248 ms** | **43.53%** |

The [comparison](validation/comparison.json) uses the [released Phase 7
memory simulation](../phase7/validation/memory.json) as the baseline. It
weights five KWS inputs and three VWW inputs equally within each model.
Each timing starts at sequence launch and ends after the probability
write drains. It includes all weight transfers and hardware Softmax.
Host input packing, program upload and readback are outside the timer.
These are engineering tests. No board latency, energy or official MLPerf
result has been established.

| Mean device time at 54 MHz | Through score write | After scores, including Softmax |
|---|---:|---:|
| KWS | 2.2062 ms | 0.0184 ms |
| VWW | 5.2332 ms | 0.0146 ms |

### What changed

- The [array](../../../rtl/phase8/array.sv) now sends adjacent channels to
  [two requantizers](../../../rtl/phase8/banks.sv). They drain 16 sums in
  eight clocks. The [engine](../../../rtl/phase8/fast_engine.sv) maps both
  bytes through the activation table and packs pairs in channel order.
  Pipeline waits fell from 14,280 to zero cycles for KWS and from
  65,993 to 7,324 cycles for VWW on the original pinned inputs.
- The [pool compiler pass](../../../tools/phase8/programs.py) proves that
  every live pooling weight equals one. It checks even-word padding and
  replaces the table with a single eight-byte transfer. Bit 0 of tile
  descriptor byte 15 selects repeated reads of the low four weight bytes.
  Other tiles keep normal addressing. The original KWS schedule transfers
  35,232 bytes per inference, down from 43,288. VWW transfers 168,804
  bytes, down from 171,356.
- The [burst adapter](../../../rtl/phase8/hs_sdram_burst_port.sv) serves
  cached read hits during read recovery. It keeps the physical command
  interval and write ordering. The [DMA controller](../../../rtl/phase8/fast_dma.sv)
  advances the read address early and separates the next scratchpad read
  from external write acceptance. The [UART command parser](../../../rtl/phase8/fast_uart_command.sv)
  registers the byte address. These changes shorten the timing paths.
- The [recipe](../../phase8/clock54.tcl) selects the new modules and the
  unchanged Phase 7 interfaces. The PLL doubles the 27 MHz input. The
  serial port runs at 750,000 baud with 72 clocks per bit. The SDRAM
  refresh period is 843 cycles.

### Checks and limits

The [40.5 MHz control](validation/control.json) isolates the design changes.
They save 19.34% on KWS and 24.70% on VWW at equal clock rates. Both
reductions exceed 30% when the design runs at 54 MHz.

The [delayed memory test](../../../test/phase8/slow_controller.sv) adds
1.185 µs to each activate acknowledgment and 0.148 µs to each refresh
acknowledgment. This takes 48 and 6 clocks at 40.5 MHz, or 64 and 8 clocks
at 54 MHz. Against the [equally delayed baseline](validation/slow7.json),
[Phase 8](validation/slow8.json) improves KWS from 4.503 to 2.893 ms
and VWW from 12.568 to 8.482 ms. This test keeps the controller's
read-data timing fixed. It does not validate physical SDRAM alignment.

The [layer monitor](validation/layers.json) checks two output bytes per
clock and the resulting bank writes against the Phase 7 integer reference
digests. It covers 358 tiles and 1,829,912 written bytes across 14 cases.
The cases include both local models, both original models and stress inputs.
The [UART tests](validation/bridge.json) check scores and probabilities
at fixed latency and with stalls. The [burst simulation](validation/memory.json)
also checks refresh and the final writes. [Recovery](validation/recovery.json)
covers a bad opcode and aborts during a delayed read and a blocked write.

The [route](validation/route.json) uses 7,218 of 10,368 logic slices,
42 of 46 block memories and 20.5 of 24 DSP blocks. Gowin reports 54.211 MHz
maximum, 0.072 ns worst setup slack and 0.226 ns worst hold slack. The
[build log](validation/build.log.gz) includes a generic input clock routing
warning (PR1014). The [timing report](validation/timing.html.gz) covers
internal timing. Check PLL lock, serial operation and the SDRAM clock
phase on the physical board.

### Reproduce without a board

Run these commands from the repository root with NumPy available.
The replay also requires Verilator and a C++ compiler.

```sh
make p8-check PYTHON="$PWD/.venv/bin/python3"
make p8-extract PYTHON="$PWD/.venv/bin/python3"
make p8-replay PYTHON="$PWD/.venv/bin/python3"
```

The check rebuilds the programs from the frozen Phase 7 archive and
verifies the [manifest](manifest.json), image, evidence and latency limits.
The extract target writes the image and programs to
`work/phase8/release/`. The replay builds the RTL in a fresh directory
and compares all recorded results. No model download is needed.

To route a fresh image, first materialize the controller from the existing
Phase 6 archive. Each new route needs its own timing and board checks.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase8/clock54.tcl
```

### First board run

1. Extract the package with `make p8-extract` as shown above.
2. Load `work/phase8/release/ushqyn.fs` into volatile FPGA memory on the
   GW2AR-LV18QN88C8/I7 revision C. Use the Phase 8 programs with this image.
   The Phase 7 image does not support broadcast weights.
3. Set `PORT` to the board's serial device and run the following command
   with pySerial installed. Use a fresh output directory per session.

```sh
.venv/bin/python3 tools/phase7/board.py --fast --run --port "$PORT" \
  --release hardware/releases/phase8/manifest.json \
  --bitstream work/phase8/release/ushqyn.fs --timer-hz 54000000 \
  --fixtures work/phase8/release/programs --check-ram --repeats 10 \
  --output work/phase8/board-session-1
```

4. Inspect the memory screen and output checks before using timings.
   The runner verifies the supplied file hash. It cannot identify the
   image loaded on the board.
5. Repeat the [Phase 7 board run](../phase7/README.md#first-board-session)
   under the same conditions. Compare each model's `mean_total_ms` in
   `original_means`. Phase 8 must take at most 70% of the measured Phase 7
   time. The existing runner's `within_published_target` field compares
   against TinyNPU, so it answers a different question.
