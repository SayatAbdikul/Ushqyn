#!/usr/bin/env python3
"""Exercise fast DMA recovery and replay a verified fixture on the same DUT."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.phase7.simulate_bridge import FAST_SOURCES, digest, fixture_info


def simulate(fixture, out):
    info = fixture_info(fixture,fast=True)
    build = out.resolve()/"build"
    build.mkdir(parents=True,exist_ok=True)
    sources = [s for s in FAST_SOURCES if s!="test/phase7/bridge.cpp"]
    sources.append("test/phase7/recovery.cpp")
    files = [*FAST_SOURCES,"test/phase7/recovery.cpp","test/phase7/run_recovery.py",
             "tools/phase7/simulate_bridge.py","tools/phase7/program_limits.py",
             "tools/phase7/softmax.py"]
    report = dict(status="running",physical_board=False,engine="fast",
                  scope="UART bridge with abstract RAM, one hard reset and three fault injections",
                  sources={name:digest(ROOT/name) for name in files},**info,
                  verilator=subprocess.check_output(["verilator","--version"],text=True).strip())
    path = out/"report.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    with (out/"build.log").open("w") as log:
        subprocess.run(["verilator","--cc","--exe","--build","-j","2","--public-flat-rw",
                        "--top-module","phase7_uart_burst_bridge","--Mdir",str(build),
                        "-Wno-fatal",*[str(ROOT/name) for name in sources]],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    executable = build/"Vphase7_uart_burst_bridge"
    faults,runs = out/"faults.jsonl",out/"runs.jsonl"
    subprocess.run([executable,fixture,faults,runs],check=True)
    injected = [json.loads(row) for row in faults.read_text().splitlines()]
    baseline,*reruns = [json.loads(row) for row in runs.read_text().splitlines()]
    if len(injected)!=3 or len(reruns)!=3 or any(row!=baseline for row in reruns):
        raise ValueError("missing faults or a different timing or check count after recovery")
    report.update(status="passed",baseline=baseline,stall_seed=6063,
                  executable_sha256=digest(executable),
                  results=[dict(**fault,rerun=row) for fault,row in zip(injected,reruns,strict=True)])
    path.write_text(json.dumps(report,indent=2)+"\n")
    print("Recovery passed",path)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture",type=Path,
                        default=ROOT/"work/phase7/release-programs/original-kws-pinned")
    parser.add_argument("--output",type=Path,default=ROOT/"work/phase7/recovery")
    args = parser.parse_args()
    simulate(args.fixture,args.output)
