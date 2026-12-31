# Phase 7 arithmetic and memory tests

The [tile](../../rtl/phase7/banks.sv) combines six operand banks,
the [4 × 4 array](../../rtl/phase7/array.sv) and one
[requantization pipeline](../../rtl/phase7/post.sv).
The testbench supplies addresses and per-channel parameters. Timing here
excludes the system controller, activation lookup, external memory, model
loading, clock generation and host interface.

## Run the tests

From the repository root, run the following commands. The first uses
Verilator and a C++ compiler. The others use Gowin and create fresh
directories under `work/phase7/`. No command accesses the board.

```sh
python3 test/phase7/run_array.py
python3 hardware/phase7/array_route.py
python3 hardware/phase7/array_route.py --post
python3 hardware/phase7/array_route.py --tile --weight-depth 1024
```

Use `--tile-only` or `--post-only` with the simulation command to test
one subsystem. The route script writes its source hashes and results to
`summary.json`. Each probe directory also contains a log and the generated
Verilog wrapper, constraints and build script.

## Operand and output conventions

Each accepted beat supplies four pixels and four output channels.
`K_LANES` selects one or two reduction terms per beat in dense mode.
Depthwise mode uses one tap and 16 independent input bytes in either case.
Read byte 0 from the least significant bits. Keep the whole request stable
until `in_valid && in_ready`. All addresses below use word indices.

1. Load 64-bit words while idle. Use `load_weight` to select the store.
   Four activation banks have 2,048 32-bit words each. The two weight
   banks each have `WEIGHT_DEPTH` words, either 1,024 or 2,048.
2. Supply one 13-bit activation address per pixel. For a flattened pixel
   index `p`, input channel `c` and `g = ceil(input_channels / 4)`,
   the 32-bit word address is `((p / 4) * g + c / 4) * 4 + p % 4`
   using integer division. The low two bits select the bank.
   Clear a pixel's mask bit to substitute the signed input zero point
   from `in_pad`. Conflicting requests to a bank take additional cycles.
3. For output channel group `j` and reduction index `k`, use weight
   word `j * round_up(reduction_length, 2) + k`. Set `in_offset = c % 4`
   in dense mode. A two-term dense beat starts at even offsets and
   even weight addresses. Zero the unused high weight word on an odd tail.
4. Assert `in_first` for the first beat and `in_last` for the final beat.
   Supply four corrected biases, nonnegative multipliers, shifts and
   signed output zero points on the final beat. The two-entry queue keeps
   them in order. A single-beat block asserts both flags.
5. Accept each output on `out_valid && out_ready`.
   `out_index = 4 * pixel + channel` runs from 0 through 15, including
   padded lanes. The controller discards unused results. A flush abandons
   pending pipeline data and tags. Memory contents persist.

The external activation port uses 64-bit words and eight byte enables.
Read while idle. The requested word is available after the next rising
edge. Writes can occur during issue if the destination cannot overwrite
any remaining input. The controller enforces that condition and prevents
two activation writers from issuing together.

The array accumulates signed uncentered products. Prove that every
prefix fits `ACC_BITS` before using a program. The array has no runtime
overflow trap. The output unit adds the corrected bias once, multiplies,
rounds right shifts to nearest with ties away from zero, adds the output
zero point, and clamps to signed INT8. It accepts one sum per clock and
holds all seven pipeline stages on an output stall.

## Simulation results

Verilator 5.044 passed 7,568 raw sum checks per array variant. The post
test checked 173,445 outputs. It covers all shift values, ties, signed
endpoints, clipping, flushes and 15,437 cycles of output backpressure.
The tile test checked 9,536 outputs per configuration. It verifies all
256 write masks, full 32 KiB readback, simultaneous disjoint reads and
writes, one to four requests to the same bank, stalls and flushes.

Each timing in the table covers 64 consecutive blocks, including pipeline
fill and drain. The source supplies the next beat immediately. The sink
is always ready. Dense blocks have 64 reduction terms. Depthwise blocks
have nine taps. The serial control holds off the next block until the
preceding block's last output transfer.

| Path | Multipliers | Dense cycles | Depthwise cycles |
|---|---:|---:|---:|
| Array, serial | 16 | 5,185 | 1,665 |
| Array, overlapped | 16 | 4,114 | 1,035 |
| Array, serial | 32 | 3,137 | 1,665 |
| Array, overlapped | 32 | 2,066 | 1,035 |
| Tile, overlapped | 16 | 4,123 | 1,044 |
| Tile, overlapped | 32 | 2,075 | 1,044 |

With a two-way conflict on each depthwise beat, both tiles take 1,179
cycles. The second multiplier per cell helps only dense work. The tile
counts exclude the initial operand loads.

## Isolated place and route

Gowin V1.9.11.03 Education targeted GW2AR-LV18QN88C8/I7 revision C.
The internal timing constraint was 18.518 ns. The probe includes a
shift-register input source and a registered output parity check.
Gowin issued warning PR1014 for generic clock routing. Treat maximum
frequency as a comparison between isolated builds. It does not establish
an operating frequency for a complete system.

| Path | Multipliers | Sum bits | Logic slices | Block RAM | DSP units | Maximum MHz |
|---|---:|---:|---:|---:|---:|---:|
| Array | 16 | 21 | 963 | 0 | 4 | 140.560 |
| Array | 16 | 32 | 1,345 | 0 | 4 | 132.042 |
| Array | 32 | 21 | 438 | 0 | 16 | 192.180 |
| Array | 32 | 32 | 540 | 0 | 16 | 145.902 |
| Post | 1 | 33-bit bias addition | 389 | 0 | 2 | 178.846 |
| Tile | 16 | 21 | 2,504 | 20 | 6 | 89.167 |
| Tile | 16 | 32 | 2,908 | 20 | 6 | 81.464 |
| Tile | 32 | 21 | 1,958 | 20 | 18 | 85.141 |
| Tile | 32 | 32 | 2,060 | 20 | 18 | 92.970 |

Gowin used 16 `MULT9X9` primitives for the smaller array.
The larger array uses 16 `MULTADDALU18X18` primitives. They also handle
the additions, which reduces the logic slice count. The output pipeline
uses one `MULT36X36`. The tile builds include 32 KiB of activation
storage, 8 KiB of weight storage, feedback writes and the external
activation memory access port. All rows use the overlapped output path
where applicable. No setup or hold violations were reported.
