# Effect of output overlap and dense multiplier count

Output overlap cuts tile cycles by 37.1% for keyword spotting (KWS) and
49.3% for visual wake words (VWW). Only the issue rule changes from A to B.
The second dense lane then cuts the remaining cycles by 40.6% and 26.5%.

| Variant | Multipliers | Issue rule | KWS cycles | VWW cycles |
|---|---:|---|---:|---:|
| A | 16 | Wait for all 16 output bytes | 297,105 | 580,654 |
| B | 16 | Overlap the next block with output | 186,781 | 294,600 |
| C | 32 | Same overlap, two dense terms per cell | 110,909 | 216,401 |

These counts cover independent tile replays with pinned inputs. Each tile
starts with reference activations, weights and channel parameters.
The timer starts at the first issue attempt. It stops after the last
output and pipeline drain. The counts exclude bank loads, output stores,
inter-layer transfers, host patch preparation, system control and Softmax.
The replay uses 16 KiB of weight storage. An integrated controller can use
different tiling and storage. These results measure only the tile datapath.

## Reproduce the comparison

1. Generate the baseline with both lane counts. Skip this step to reuse
   the existing `work/phase7/tile-replay` files.
2. Run the comparison with Verilator.

```sh
.venv/bin/python3 tools/phase7/tile_replay.py
python3 test/phase7/run_ablation.py
```

The comparison writes `work/phase7/ablation.json`. It records file hashes,
all tile traces, per-layer counts and paired speedups. Each variant runs
the unchanged [C++ scheduler](replay.cpp) on the same input files.
For A, the [test wrapper](ablation.sv) blocks new requests after the
last accepted reduction beat. It releases the barrier on the cycle
after output index 15 transfers through the requantizer. The original
tile and the output sink are identical in A and B.

All three variants checked 72,076 KWS output bytes and 192,903 VWW
output bytes. B and C matched every field of the original tile traces.

## Utilization

The numerator counts multiply-accumulates (MACs) for valid outputs of
the compact graph. This includes spatial padding. It excludes padded
output lanes, odd reduction tails and global pooling. The denominator
is the number of installed multipliers times all timed cycles.

| Model | MACs | A | B | C |
|---|---:|---:|---:|---:|
| KWS | 2,656,768 | 55.89% | 88.90% | 74.86% |
| VWW | 3,798,827 | 40.89% | 80.59% | 54.86% |

C saves time only on dense layers. Depthwise and pooling layers use one
lane per cell in every variant. They take 34,875 KWS cycles and 74,721
VWW cycles in both B and C. For VWW, C saves 99,701 issue beats but
adds 21,466 stalls and 36 drain cycles. The net saving is 78,199 cycles.
Stalls count all rejected valid requests, including the barrier in A.
