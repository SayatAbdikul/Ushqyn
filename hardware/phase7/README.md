# Phase 7 hardware builds

Use [the release package](../releases/phase7/README.md) for board tests.
For a new route, use the Gowin Education installation and a fresh build
directory. The [reproduction steps](../../docs/research/PHASE_7.md#reproduction)
describe the controller dependency and source hashes.

| Recipe | Clock | Engine and DMA | Programs |
|---|---:|---|---|
| [clock40.tcl](clock40.tcl) | 40.5 MHz | 32 multipliers, pipelined transfers | `compile_fast.py` |
| [overlap.tcl](overlap.tcl) | 27 MHz | Same design at the control clock | `compile_fast.py` |
| [fast.tcl](fast.tcl) | 27 MHz | 32 multipliers, original transfer controller | `compile_fast.py` |
| [build.tcl](build.tcl) | 27 MHz | Phase 6 engine with new Softmax | `fixtures.py` |

Each recipe selects one implementation of the shared interfaces.
Supply the complete recipe to [route.py](route.py). The default recipe
builds the compatibility experiment.

```sh
.venv/bin/python3 tools/phase6/selected_release.py materialize
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase7/clock40.tcl
.venv/bin/python3 hardware/phase7/route.py --recipe hardware/phase7/overlap.tcl
```

The script prints a new folder under `work/phase7/`. Inspect `build.log`
and `report.json`. Check the full vendor timing report before using a
new image. The tool exits with an error if the route lacks timing data,
exceeds its frequency limit, has violated setup or hold endpoints, or
if an input source changes during the build.

[Array probe builds](array_route.py) measure isolated logic. They omit
the memory controller and host. They cannot run the model programs.
