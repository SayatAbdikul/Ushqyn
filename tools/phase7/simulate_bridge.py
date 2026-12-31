#!/usr/bin/env python3
"""Run the Phase 7 burst bridge with real commands and an abstract RAM port.

Without --fixtures, extend the four frozen selected-release fixtures under
--output. This path is for regression testing the original engine. The
external memory model does not measure SDRAM timing or board latency.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

if __package__:
    from .softmax import COMMAND, LUT, SDRAM, append_softmax, softmax, table_bytes
    from .program_limits import validate_program
else:
    from softmax import COMMAND, LUT, SDRAM, append_softmax, softmax, table_bytes
    from program_limits import validate_program

ROOT = Path(__file__).resolve().parents[2]
SELECTED = ROOT / "hardware/releases/phase6/selected"
SOURCES = [
    "rtl/v2/target_pkg.sv", "rtl/v2/requantizer.sv", "rtl/phase6/selected_engine.sv",
    "rtl/v2/scratchpad.sv", "rtl/v2/tile_dma.sv", "rtl/v2/tiled_core.sv",
    "rtl/phase7/softmax.sv", "rtl/phase7/tile_sequencer.sv",
    "rtl/phase7/uart_burst_command.sv", "rtl/phase7/uart_burst_bridge.sv",
    "test/phase7/bridge.cpp",
]
FAST_SOURCES = [
    "rtl/v2/target_pkg.sv", "rtl/v2/scratchpad.sv", "rtl/phase7/fast_dma.sv",
    "rtl/phase7/array.sv", "rtl/phase7/post.sv", "rtl/phase7/banks.sv",
    "rtl/phase7/issue.sv", "rtl/phase7/fast_engine.sv", "rtl/phase7/fast_core.sv",
    "rtl/phase7/softmax.sv", "rtl/phase7/fast_sequencer.sv",
    "rtl/phase7/fast_uart_command.sv", "rtl/phase7/uart_burst_bridge.sv",
    "test/phase7/bridge.cpp",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_fixture(name, out):
    """Derive a Q20 table from the v2 classifier's calibrated logit scale."""
    source = SELECTED / "fixtures" / name
    model = name.split("-")[0]
    manifests = ROOT / "benchmarks/manifests"
    boundary = json.loads((manifests / f"{model}.boundary.json").read_text())
    ranges = json.loads((manifests / f"{model}.calibration.json").read_text())["ranges"]
    lo, hi = ranges[boundary["accelerator_output"]]
    scale = (max(0, hi)-min(0, lo))/255
    table = table_bytes(scale if scale else 1.0)
    scores = (source / "output.bin").read_bytes()
    payload = (source / "payload.bin").read_bytes()
    table_ext = (len(payload)+7) & ~7
    prob_ext = table_ext + LUT.size
    commands = append_softmax((source / "commands.bin").read_bytes(), table_ext, prob_ext, len(scores))
    folder = out / "selected" / name
    folder.mkdir(parents=True, exist_ok=True)
    lines = (source / "checks.txt").read_text().splitlines()
    for filename in ["input.bin"] + [line.split()[1] for line in lines]:
        (folder / filename).write_bytes((source / filename).read_bytes())
    (folder / "commands.bin").write_bytes(commands)
    (folder / "payload.bin").write_bytes(payload.ljust(table_ext,b"\0") + table)
    (folder / "probabilities.bin").write_bytes(softmax(scores, table))
    (folder / "checks.txt").write_text("\n".join([*lines, f"{prob_ext} probabilities.bin", ""]))
    return folder


def fixture_info(folder, *, fast=False):
    files = ["payload.bin", "commands.bin", "input.bin", "checks.txt"]
    outputs = {}
    for line in (folder / "checks.txt").read_text().splitlines():
        addr, filename = line.split()
        data = (folder / filename).read_bytes()
        files.append(filename)
        outputs[int(addr)] = data
    commands = (folder / "commands.bin").read_bytes()
    payload = (folder / "payload.bin").read_bytes()
    manifest = folder / "manifest.json"
    meta = json.loads(manifest.read_bytes()) if manifest.exists() else {}
    validate_program(commands,meta,fast=fast)
    if meta and any(meta["hashes"].get(k)!=digest(folder/k) for k in files):
        raise ValueError(f"{folder} changed since packaging")
    if len(payload)>SDRAM or len(commands)<96:
        raise ValueError(f"{folder} exceeds a memory limit or lacks the Softmax tail")
    rows = list(COMMAND.iter_unpack(commands))
    scores = next(row for row in reversed(rows[:-6]) if row[0]==1)
    classes = scores[3]
    table_ext, prob_ext = rows[-5][1], rows[-3][1]
    rebuilt = append_softmax(commands[:-96]+bytes(16), table_ext, prob_ext, classes)
    if rebuilt != commands:
        raise ValueError(f"{folder} invalid tail")
    table = payload[table_ext:table_ext+LUT.size]
    logits = outputs[scores[1]]
    expected = outputs[prob_ext]
    if len(logits) != classes or expected != softmax(logits, table):
        raise ValueError(f"{folder} invalid score or probability reference")
    return dict(fixture=folder.name, scores_hex=logits.hex(), probabilities_hex=expected.hex(),
                fixture_files={name:digest(folder / name) for name in files})


def simulate(fixtures, out, seeds=(0,6063), hold=41, *, fast=False):
    out = out.resolve()
    build = out / ("build-fast" if fast else "build")
    sources = FAST_SOURCES if fast else SOURCES
    build.mkdir(parents=True, exist_ok=True)
    if hold < 1 or hold > 1000000 or not seeds or any(not 0<=s<2**32 for s in seeds):
        raise ValueError("invalid stress parameters")
    metadata = [fixture_info(f,fast=fast) for f in fixtures]
    with (out / "build.log").open("w") as log:
        subprocess.run(["verilator","--cc","--exe","--build","-j","2","--public-flat-rw",
                        "--top-module","phase7_uart_burst_bridge","--Mdir",str(build),
                        "-Wno-fatal",*[str(ROOT / name) for name in sources]],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    executable = build / "Vphase7_uart_burst_bridge"
    report = dict(status="running", physical_board=False,
                  engine="fast" if fast else "selected",
                  scope="Phase 7 UART burst bridge, abstract RAM and delayed final write",
                  sources={name:digest(ROOT / name) for name in sources},
                  executable_sha256=digest(executable),
                  verilator=subprocess.check_output(["verilator","--version"],text=True).strip(),
                  results=[])
    report_path = out / "report.json"
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    for seed in seeds:
        output = out / f"seed-{seed}.jsonl"
        subprocess.run([str(executable),str(seed),str(hold),str(output),*map(str,fixtures)],check=True)
        rows = [json.loads(x) for x in output.read_text().splitlines()]
        for info, row in zip(metadata,rows,strict=True):
            if fast and row["overlap_cycles"]:
                raise ValueError("fast schedule overlapped engine and DMA")
            report["results"].append(dict(**info,**row,stall_seed=seed,status="passed"))
    report["status"] = "passed"
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fixtures",type=Path,nargs="+")
    parser.add_argument("--fast",action="store_true",help="build the fast engine for fast fixtures")
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,6063])
    parser.add_argument("--hold",type=int,default=41,help="cycles to hold the last write pending")
    args = parser.parse_args()
    if args.fast and not args.fixtures:
        parser.error("--fast requires --fixtures")
    if args.fixtures and len(args.fixtures)==1 and not (args.fixtures[0]/"commands.bin").exists():
        root = args.fixtures[0]
        args.fixtures = [root / row["name"] for row in json.loads((root / "manifest.json").read_bytes())]
        if not args.fixtures:
            parser.error("empty fixture manifest")
    fixtures = args.fixtures or [selected_fixture(f"{model}-{case}",args.output)
                                 for case in ("pinned","stress") for model in ("kws","vww")]
    simulate(fixtures,args.output,args.seeds,args.hold,fast=args.fast)


if __name__ == "__main__":
    main()
