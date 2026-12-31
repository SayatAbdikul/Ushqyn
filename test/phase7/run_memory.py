#!/usr/bin/env python3
"""Run fast Phase 7 programs through the UART byte bridge and burst SDRAM port.

The phase 4 test controller models the user interface. CLOCK_HZ selects the
refresh period. The run does not model the PHY or measure board performance.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.simulate_bridge import FAST_SOURCES, digest, fixture_info

EXTRA = [
    "rtl/v2/sdram_refresh.sv", "rtl/v2/hs_sdram_burst_port.sv",
    "test/phase4/sdram_hs_contract_model.sv", "test/phase7/memory.sv",
    "test/phase7/memory.cpp",
]
CLIENT = "test/phase7/bridge.cpp"


def client_headers(build):
    """Reuse the original client's checks while leaving its abstract RAM test intact."""
    source = (ROOT / CLIENT).read_text()

    def section(first, after):
        start = source.index(first)
        return source[start:source.index(after, start)]

    # Keep the parser and the transaction helpers, excluding the synthetic RAM.
    (build / "bridge_uart.inc").write_text(
        section("static void check(", "static void commit(")
        + section("static Bytes command(", "static void run("))
    # Skip only the synthetic stall controls and its report formatter.
    (build / "bridge_run.inc").write_text(
        section("    auto payload=file(", "    stalls=false;")
        + section("    command(7);", "    rng.seed(seed);")
        + section("    running=true;", "    output<<"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock-hz", type=int, default=27000000,
                        help="SDRAM refresh clock in Hz, e.g. 27000000 or 40500000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, nargs="+", required=True,
                        help="one or more fast fixture folders or an aggregate manifest.json")
    args = parser.parse_args()
    if not 128000 <= args.clock_hz <= 2147483647:
        parser.error("clock must allow at least two refresh counter ticks and fit int32")
    fixtures = []
    for path in args.fixtures:
        if path.is_file():
            fixtures.extend(path.parent / row["name"] for row in json.loads(path.read_text()))
        else:
            fixtures.append(path)
    if not fixtures:
        parser.error("no fixtures")
    metadata = [fixture_info(folder, fast=True) for folder in fixtures]
    out = args.output.resolve()
    build = out / "build"
    build.mkdir(parents=True, exist_ok=True)
    sources = [name for name in FAST_SOURCES if name != CLIENT] + EXTRA

    def hashes():
        return {name: digest(ROOT / name) for name in [*sources, CLIENT, "test/phase7/run_memory.py"]}

    report = dict(status="running", physical_board=False, engine="fast",
                  scope="UART bytes, burst port, refresh scheduler and HS user-interface model",
                  clock_hz=args.clock_hz, refresh_period_cycles=args.clock_hz // 64000,
                  sources=hashes(), results=[],
                  verilator=subprocess.check_output(["verilator", "--version"], text=True).strip())
    report_path = out / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        client_headers(build)
        with (out / "build.log").open("w") as log:
            subprocess.run(["verilator", "--cc", "--exe", "--build", "--assert", "-j", "2",
                            "--top-module", "phase7_memory", "--Mdir", str(build),
                            f"-GCLOCK_HZ={args.clock_hz}", "-Wno-fatal",
                            *(ROOT / name for name in sources)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        executable = build / "Vphase7_memory"
        report["executable_sha256"] = digest(executable)
        if hashes() != report["sources"]:
            raise ValueError("sources changed during build")
        output = out / "cycles.jsonl"
        subprocess.run([executable, output, *fixtures], check=True)
        rows = [json.loads(row) for row in output.read_text().splitlines()]
        for folder, info, row in zip(fixtures, metadata, rows, strict=True):
            if row["overlap_cycles"] or info != fixture_info(folder, fast=True):
                raise ValueError(f"{folder} unexpected overlap or fixture change")
            report["results"].append(dict(**info, **row, status="passed"))
        report["status"] = "passed"
    except BaseException:
        report["status"] = "failed"
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
