# Phase 7 SDRAM system simulation

The [test top](memory.sv) connects the fast UART burst bridge to the
[burst port](../../rtl/v2/hs_sdram_burst_port.sv) and its refresh scheduler.
The [controller model](../phase4/sdram_hs_contract_model.sv) implements the
user interface of the high-speed SDRAM controller. It stores 8 MiB and
checks that each burst transfers 16 aligned 32-bit words.

## Run the simulation

Use Verilator and a C++ compiler. Start in the repository root after
`make p7-extract`.
Use the directory that contains the aggregate fixture manifest.

```sh
python3 test/phase7/run_memory.py --clock-hz 40500000 \
    --fixtures work/phase7/release/programs/manifest.json \
    --output work/phase7/memory-contract-405
```

To run one input, pass its directory to `--fixtures`. Use
`--clock-hz 27000000` to test the 27 MHz refresh schedule. Each run
writes the build log, cycle counts and `report.json` to the output
directory. Use a different output directory to keep each result.

The runner reads `FAST_SOURCES` from the bridge simulation. It copies
the UART helpers and the upload, launch and verification steps from
[bridge.cpp](bridge.cpp) into generated headers. The test keeps the same
controller across inputs. Each input starts with a bridge reset.
The refresh phase therefore depends on previous transfers.

## Read the report

- `score_cycles` ends at the score checkpoint. `elapsed_cycles` includes
  the Softmax table load, computation, probability write and final drain.
  Both exclude host uploads and result readback.
- A beat transfers 8 bytes at the port. A burst transfers 64 bytes at the
  controller. `strobed_write_bytes` counts only enabled bytes.
- `blocked_request_cycles` counts cycles with a request waiting for
  acceptance. This count excludes the wait for read responses.
- `final_write_hold_cycles` measures the time from acceptance of the
  final output beat until the burst port clears its dirty write buffer.
  The sequencer must stay busy while the write is pending.

The test checks the UART readback of short tensors. At the first score
timestamp it checks the independent cycle count and committed score bytes.
It requires a clean write buffer at that edge. It also compares
every expected tensor byte directly with the controller's memory.
The controller and byte interface omit physical SDRAM delays, clock
phase and UART bit timing. The clock argument sets the refresh period.
It gives no evidence of timing closure or measured board latency.
