# Beating TinyNPU on the Tang Nano 20K

**Test a banked 4 × 4 array with an independent output pipeline.** Start with 16 multipliers. Give the same array a 32-multiplier option by doing two reduction terms per cycle. Keep Ushqyn's compiler optimizations. The clearest advantage is less work on visual wake words (VWW). Keyword spotting (KWS) is the tougher test of sustained compute speed.

This study records the estimates that guided the redesign. See the [Phase 7 package](../../hardware/releases/phase7/README.md) for the implementation, routing results, simulations and remaining board tests.

## 1. The target

| Device execution | KWS | VWW |
|---|---:|---:|
| Ushqyn, 27 MHz, median | 1,119,142 cycles · 41.450 ms | 2,157,255 cycles · 79.898 ms |
| TinyNPU, 54 MHz, mean | 332,786.7 cycles · 6.163 ms | 945,732.3 cycles · 17.514 ms |
| Speedup required to tie | 6.73× | 4.56× |
| Cycle reduction factor required if we reach 54 MHz | 3.36× | 2.28× |
| Proposed target at 54 MHz, 10% lower latency than TinyNPU | ≤299,508 cycles · 5.55 ms | ≤851,159 cycles · 15.76 ms |

The last row is an engineering target I chose to leave margin. A win requires a repeatable comparison on the same inputs with equivalent outputs and quality.

**What the clocks measure.** [TinyNPU's P6 hardware and P7 compiler](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/README.md#L9-L23) run through Softmax. The [board log](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/evaluation/npu/reports/npu_p7_board.csv) has 15 optimized KWS trials on five inputs and six VWW trials on three photos. It excludes feature extraction, CPU packing and host transfers. I checked the sample counts, cycle counter identities, status, DMA totals and arithmetic means. The medians give the same times to three decimals.

[Ushqyn's selected release](../../hardware/releases/phase6/selected/README.md) stops at integer class scores. The host chooses the largest score. Each median uses three timed runs of one input after warmup. The sequencer counts on-board transfers. Host upload and readback are separate. Both designs start from [the same upstream model revision](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/sdk/app/u55_models/README.md), but TinyNPU uses the published INT8 models and Ushqyn [quantizes the source models independently](../../benchmarks/README.md#results-and-scope--september-9-2026). Compaction gains depend on those weights. These are engineering comparisons. Neither test establishes an [official MLPerf Tiny ranking](https://mlcommons.org/benchmarks/inference-tiny/).

## 2. How TinyNPU works

```mermaid
flowchart LR
    CPU["Ibex CPU · 27 MHz"] --> Bridge["Clock crossing"]
    Bridge --> Front["64-byte descriptors · 54 MHz"]
    Front --> Engine["Operator control"]
    RAM["8 MiB SDRAM"] <--> DMA["Queued DMA · 54 MHz"]
    DMA --> Front
    DMA --> X["4 activation banks"]
    DMA --> W["2 weight banks"]
    X --> M["4 pixels × 4 outputs"]
    W --> M
    Engine --> M
    M --> Q["Scale, clip and pack"]
    Q --> DMA
```

### One pointwise convolution

1. The CPU starts a list. The [dispatcher](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/rtl/npu/op_dispatch.sv) fetches 16 words per instruction. The fast clock domain contains both the accelerator and SDRAM controller. The CPU stays out of the inner loop.
2. The engine loads a spatial tile. Four adjacent channels share one 32-bit word. The [activation store](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/rtl/npu/tn_operand_cache.sv#L26-L69) has four banks of 2,048 words each. Pixel index modulo four selects the bank. Two more banks store even and odd reduction terms for four output channels.
3. Each of four pixels supplies two input values. Each input contributes to four output channels. The [arithmetic array](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/rtl/npu/tn_mac.sv#L19-L79) therefore issues up to 32 multiply-accumulates (MACs) per clock. It uses registered signed 9 × 9 multipliers, a registered pair sum and 16 independent 30-bit sums. It subtracts the input zero point before multiplication and adds bias later.
4. The engine can [prefetch the next four filters](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/rtl/npu/tn_engine.sv#L282-L318) near the end of the current group. Eligible short reductions use two slots. Some long dense reductions reuse storage after its last read. Fused residual addition competes for this read path. The [compiler](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/tools/tinynpu/p7_schedule.py#L19-L53) weighs saved transfers against lost prefetch.
5. The [controller](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/rtl/npu/tn_engine.sv#L565-L609) drains the arithmetic pipeline before issuing output values. One [quantizer](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/rtl/npu/tn_quant.sv) accepts one sum per cycle. [Early writes](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/rtl/npu/tn_post.sv#L153-L176) overlap some stores with the last outputs. The next block's dot products still wait.

**Why 32 is a peak.** A full 64-input pointwise block needs 32 dot-product cycles for 16 outputs. A 3 × 3 depthwise block needs only nine dot-product cycles for 16 outputs. Depthwise convolution and the dedicated RGB input path use one product per cell. The second multiplier is idle. A fully connected layer with one pixel uses at most one of four spatial rows. The [spatial path](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/docs/npu_design_zh.md#L129-L175) replicates rows across banks to read four windows at once.

**Memory system.** The accelerator has 32 KiB for activations, 16 KiB for weights, 4 KiB for lookup tables, 2 KiB for dense input rows and a 672-byte Softmax table. Direct memory access (DMA) uses a four-entry read queue and an eight-entry write queue. [The controller](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/docs/npu_design_zh.md#L105-L125) uses four-word SDRAM bursts, limits page segments to 32 useful words and drains pending writes before ordinary reads. Instructions finish after DMA drains. This leaves an opportunity to keep intermediate results on chip across instructions.

**What P7 actually gained.** In KWS, [packing 2 × 2 neighborhoods](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/dv/p7_kws.py#L16-L42) converts the first 10 × 4 stride-two filter to 5 × 2 with four channels and unit stride. Padded input falls from 1,960 to 600 bytes. KWS cycles fall 16.67%. [Separate CPU measurements](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/docs/npu_history_zh.md#L31-L45) add about 0.149 ms for packing. VWW time is unchanged. Ushqyn already reads a 490-byte KWS input. Its opportunity is to reuse each window across all output channels.

## 3. Where Ushqyn has leverage

| Resource | Ushqyn | TinyNPU |
|---|---:|---:|
| Occupied configurable logic slices, out of 10,368 | 10,090 | 10,028 |
| Block RAMs, out of 46 | 38 | 46 |
| DSP blocks, out of 24 in Gowin reporting units | 9.5 | 18.75 |
| Routed maximum core frequency | 28.826 MHz | 54.308 MHz |

Sources are the [Ushqyn build manifest](../../hardware/releases/phase6/selected/manifest.json) and [TinyNPU P6 implementation report](https://github.com/lc-may/tiny_npu/blob/10052ef84931581ac69cb9e91b2f5b489ada8de2/evaluation/npu/reports/npu_p6_resources.csv). These are whole designs with different peripherals. The [board specification](https://wiki.sipeed.com/hardware/en/tang/tang-nano-20k/nano-20k.html) lists individual 18 × 18 multipliers separately from Gowin's DSP block count.

**Replace the existing execution path.** Only 278 logic slices remain. Our [paired pointwise experiment](PAIRED_POINTWISE_PORT_FABRIC_GATE_2026_09_29.md) saved 14.1% and 10.3% in simulation but exceeded the logic limit by 1,176 primitives. [Cache tweaks](PHASE_6_TWO_DIRECTION_SCREEN_2026_10_01.md) did not fix it. Keep the current release as the control.

| Work per inference | KWS | VWW |
|---|---:|---:|
| Original model MACs | 2,656,768 | 7,489,664 |
| Scheduled MACs after optimization, including repeated work | 2,656,768 | 3,742,673 |
| Arithmetic issue cycles with current mapping | 359,840 | 509,685 |
| Fraction of eight lanes used during issue | 92.3% | 91.8% |
| Issue count divided by median board cycles | 32.2% | 23.6% |
| Ushqyn scheduled DMA bytes | 37,446 | 212,558 |
| TinyNPU reported DMA bytes | 179,044 | 779,892 |

Ushqyn counts scheduled payload bytes, including descriptor loads. TinyNPU counts accepted words excluding instruction fetch. Neither count is bus occupancy. VWW [exact channel removal](PHASE_6_FIVE_EXPERIMENTS_V1.md#1-exact-internal-channel-compaction) is a major advantage. The [compacted graph](PHASE_6_IMPLEMENTATION_DECISION_ROUND_2026_10_01.md) has 3,733,073 MACs. The schedule repeats 9,600 at strip boundaries. Keep those savings through any layout change.

The [single 64-bit scratchpad port](../../rtl/v2/scratchpad.sv) serves DMA and the engine. The [current loop](../../rtl/phase6/selected_engine.sv#L716-L770) can request the next word during a MAC, then waits for data or another word. KWS channel planes are 125 bytes. Repeated alignment work is expensive. The arithmetic issue cycles alone take 13.33 ms KWS and 18.88 ms VWW at 27 MHz.

| Estimated engine cycles with fixed simulated RAM | KWS | VWW |
|---|---:|---:|
| First convolution | 184,988 | 483,832 |
| Depthwise convolutions | 280,584 | 573,557 |
| Pointwise convolutions | 612,696 | 872,094 |
| Pooling, classifier and halt | 9,259 | 1,398 |

I matched all 53 non-halt descriptors to the archived profile of the preceding engine. I subtracted one cycle per cached weight hit, as in the [measured change](PHASE_6_ENGINE_PROFILE_AND_PROTOTYPE_V1.md#controlled-rtl-screens). Both totals match the selected fixed-RAM simulation exactly. The family breakdown is inferred. Even eliminating all pointwise time would leave 474,831 KWS and 1,058,787 VWW engine cycles. Both exceed TinyNPU's entire cycle budget at 54 MHz.

## 4. The proposed engine

The 4 × 4 arrangement follows TinyNPU's example. Our opportunity is to combine on-chip retention and channel compaction with concurrent arithmetic and output processing. Measure each change against a version that lacks only that change. The arrangement itself is established prior work.

### Start with the output pipeline

Keep 16 running sums for four positions and four output channels. When a block finishes, copy its sums and parameter tags into a holding register. Start the next block while one pipelined quantizer drains the previous block. Apply the current bias, multiplier, rounding, zero point, saturation and activation lookup in the required order. Pack four output bytes into one bank write. Stall on a full holding register. Never let a stalled store overwrite the prior result.

This targets the short depthwise reductions that leave a large fraction of the time in output handling. One scalar pipeline is the first choice. Only replicate it if output stalls remain expensive after synthesis. Two pipelines need enough parameter and lookup-table ports.

### Give the array four pixel banks

- Store four channels per 32-bit word. Map each flattened pixel to bank `pixel mod 4`. For pointwise convolution, read one word per bank and reuse it across the next four input channels. Keep this format between compatible layers. Charge any packing at the boundary.
- Store weights by group of four output channels. With one reduction term per cycle, broadcast four activation bytes across four columns and four weights across four rows. With two terms, feed eight activation bytes and eight weight bytes. Alternate even and odd weight banks. Mask partial groups, including VWW's 57, 19 and 17 channels.
- For 3 × 3 depthwise convolution, read four adjacent pixels with four channels each. The four 32-bit banks supply the required 16 activation bytes per tap. Rotate bank outputs and use the correct padding zero point. With stride two, bank indices repeat. Budget two reads per bank for a full block. Leave the second multiplier idle.
- For the first convolution, assemble one local patch per output position. Reuse each patch for all output groups. KWS needs 5,000 useful patch bytes. Each VWW strip needs 7,776. Preserve the original input on the device side. Check the cost of building the patches against direct row buffering.
- Give the output path an independent write port. Prove that a write cannot destroy a pending input or halo. Prevent DMA from using an occupied write port. Count each resulting stall.

### Recover memory and timing margin

| Proposed local storage | Initial allocation | Reason |
|---|---:|---|
| Activation banks | 32 KiB | Four banks of 2,048 × 32 bits |
| Weight banks | 16 KiB | Two banks of 2,048 × 32 bits |
| Program | 16 KiB | All four current command lists fit individually. The largest is 15,568 bytes. |

The [existing program store](../../rtl/v2/tile_sequencer.sv#L42-L54) uses 32 KiB. Halving it could pay for the new weight banks. Keep the original release available for longer programs. Enforce the smaller limit at compile and load time. Recheck the size after changing descriptors. The longest current list has room for only 51 additional commands.

For each convolution, I padded pixel and channel counts to groups of four. I counted separate input, output and optional patch storage. The budget assumes a full layer tile can use more than half of the activation store. A rigid 16 KiB input and 16 KiB output split fails on the 19,200-byte VWW output. The largest individual working sets are **16,384 B KWS and 28,800 B VWW**. The largest individual weight tiles use 4,096 B and 6,480 B with even/odd packing. These figures exclude longer-lived tensors, parameters, lookup tables, queues and physical RAM fragmentation. We still need to allocate tensors that survive across engine launches.

**Move corrected bias out of the feedback path.** For each deployed convolution filter, every prefix of its raw signed INT8 dot product has magnitude at most `128 × sum(abs(weight))`. The following bounds come from the actual loaded bytes.

| Largest absolute bound | KWS | VWW |
|---|---:|---:|
| Dot product before bias | 522,752 · 20 signed bits | 635,776 · 21 signed bits |
| Any prefix including the absolute corrected bias | 563,866 · 21 signed bits | 9,411,855 · 25 signed bits |

Try a 21-bit accumulator per cell and one shared full-width bias addition on output. For these filters the second bound rules out INT32 overflow at every original check. Keep the raw signed input convention, including padding. Do not also subtract the zero point. Require a fresh bound for each program and a safe fallback or rejection for other weights. The [earlier 28-bit attempt](PHASE_6_FIVE_EXPERIMENTS_V1.md#3-proof-selected-narrow-accumulators) lost timing. Compare the new layout with full-width feedback in identical routes. Narrower logic alone guarantees no benefit.

### Use different memory strategies for audio and vision

**KWS.** Of 37,434 bytes read, 36,944 are immutable. Keep the hot pointwise weights and parameters resident across inputs if space permits. The four 64 × 64 weight matrices alone occupy 16 KiB. Reserve weight space for other operators or reload individual matrices. Report cold load and repeated operation separately. Count every input-dependent operation.

**VWW.** Of 157,062 bytes read, 87,846 are activations. Of 55,496 bytes written, 55,296 come from 192 transfers of 288 bytes. First measure a producer-to-consumer strip handoff across the largest remaining spills. Preserve quantization and halo rows. Charge extra computation at strip boundaries, memory conflicts and longer live ranges. Use the current optimized strip schedule as the control. The [current DMA](../../rtl/v2/tile_dma.sv) handles one outstanding transfer beat, while the [SDRAM adapter](../../rtl/v2/hs_sdram_burst_port.sv) already reads ahead and combines writes. Test a queue for sequential beats only if measured stalls justify its logic.

## 5. What would have to go right

The [budget calculator](../../tools/research/tinynpu_budget.py) evaluates each released convolution descriptor. The table assumes a **hypothetical 54 MHz compute clock** and charges the full measured 27 MHz DMA busy time in milliseconds, serialized with computation. It does not assume faster external memory. The output overlap below occurs inside the arithmetic engine.

| Candidate | KWS scenario | VWW scenario | KWS cycles left to tie | VWW cycles left to tie |
|---|---:|---:|---:|---:|
| 16 multipliers, serial output | 7.28 ms | 19.06 ms | −60,454 | −83,758 |
| 16, overlapped output | 5.76 ms | 15.81 ms | +21,974 | +91,803 |
| 16, overlapped dual output | 5.58 ms | 15.43 ms | +31,634 | +112,434 |
| 32, overlapped output | 4.35 ms | 14.28 ms | +97,750 | +174,684 |
| 32, overlapped dual output | 4.17 ms | 13.63 ms | +107,410 | +209,589 |

**Interpretation.** At 16 multipliers, overlap saves 82,428 KWS and 175,561 VWW cycles in this accounting model. Adding a second output pipeline then saves only 9,660 and 20,631 more. Moving to 32 multipliers with one pipeline saves 75,776 and 82,881 relative to the 16-multiplier overlapped version. The 32-multiplier option has the better margin if it fits. At 40.5 MHz the 16-multiplier option misses both targets. The 32-multiplier option with one pipeline still has about 34,095 and 50,485 cycles left to tie.

**Accounting assumptions**

- One block produces up to 16 outputs. Pointwise and first convolutions use `ceil(pixels / 4) × ceil(output_channels / 4)` blocks. A block needs one or two reduction terms per cycle. Round up odd reductions. Depthwise starts each row separately and pays for stride-two bank conflicts.
- Assume four extra cycles per block for control and pipeline transitions. A scalar output path takes 16 issue cycles including invalid tail slots. With overlap, each block interval costs the larger of compute plus control or output issue. Drain the last output block of every convolution. At eight extra cycles per block, the 16-multiplier design with one pipeline has only 8,522 KWS cycles left to tie.
- Allow one cycle per patch byte, six per command, 64 per convolution descriptor, two per output channel and 320 per fused activation table. Keep current simulated pool, classifier and halt cycles. These are explicit cost assumptions. The release uses 11 KWS and 42 VWW engine launches.
- DMA busy time is 1.448 ms KWS and 8.314 ms VWW. Charging all of it discards today's small compute overlap. The new layout could change the traffic. The model assumes local operands arrive on schedule and omits extra format conversions, arbitration delays, final pipeline latency, clock-crossing delays, Softmax and extra allocations. **Positive slack is a budget for those costs. It is not evidence of a win.**

The current board wrapper [uses 27 MHz for the host and memory interface](../../hardware/phase6/selected_host27.sv#L13-L50). A faster engine needs a separately verified clock crossing or a retimed full system. Check clock constraints, reset, refresh, final write completion and the serial baud rate. The current 28.826 MHz route cannot run at 54 MHz.

## 6. Experiment order and stop conditions

1. **Check memory placement.** Lower both real programs into the proposed banks. Verify each tensor address, lifetime, halo, padding byte, transfer and partial write. Reject any hidden off-chip spill. Include it explicitly in a revised schedule before continuing.
2. **Route a representative compute block early.** Compare 16 and 32 multipliers with the same four banks, weight stores, quantizer, activation table, command fetch and output backpressure. Include the input convolution and stride-two depthwise path. Compare serial and overlapped output. Measure stalls by cause. Use full-system placement to decide clock and area.
3. **Verify arithmetic.** Compare all intermediate tensors with the integer reference. Test both pinned and stress inputs, odd shapes, saturated results, half-way rounding, padding, delayed writes and aborts. Keep the existing overflow behavior for the generic path.
4. **Choose by elapsed time.** Convert real cycles at the achieved clock. Include any extra layout or output work. At 54 MHz, favor the configuration below the 10% margin targets in section 1. If a wider design loses its gain to clock or stalls, keep the smaller version.
5. **Repeat on one board.** Pin the models, calibration, inputs and scoring. First compare matched INT8 artifacts and output boundaries. Separately report the best accuracy-qualified compiler result for each system. Include Softmax on both or measure both at class scores. Report packing, cold starts and host transfers separately. Alternate builds over multiple sessions and keep raw traces. Measure energy per inference before claiming efficiency.

For an official comparison, run the [MLCommons runner and approved data](https://github.com/mlcommons/tiny/blob/master/benchmark/MLPerfTiny_Rules.adoc#5-benchmark-runner). Our [research accuracy sets](../../benchmarks/README.md#results-and-scope--september-9-2026) and the peer's short trials do not settle that comparison. TinyNPU has no anomaly detection result in the P7 table. A new anomaly detection measurement would establish a baseline.

## Reproduction

Run from the repository root with Python 3. The default uses pinned peer aggregates. The optional CSV check reads the [original P7 log](https://raw.githubusercontent.com/lc-may/tiny_npu/10052ef84931581ac69cb9e91b2f5b489ada8de2/evaluation/npu/reports/npu_p7_board.csv) and verifies its SHA-256 before computing the means.

```sh
python3 tools/research/tinynpu_budget.py
python3 tools/research/tinynpu_budget.py --gap 8
python3 tools/research/tinynpu_budget.py --mhz 40.5
python3 tools/research/tinynpu_budget.py --p7-board /path/to/npu_p7_board.csv
```

The script reads the [selected release](../../hardware/releases/phase6/selected/manifest.json) and [archived profile](evidence/phase6/engine-candidate-v2/manifest.json). It never programs the board. The study provides no new RTL, synthesis, energy or board results.
