#!/usr/bin/env python3
"""Verify a Phase 7 package offline. Only --run opens an existing UART.

The caller loads the matching image separately. The supplied .fs hash
identifies the file, not the active FPGA configuration. This short screen
does not measure full accuracy or constitute an MLPerf submission.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import struct
import sys
from time import monotonic, sleep

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/phase6"), str(ROOT / "tools/phase2")]
from host import RESET
from uart_burst import BurstTiledClient
from tools.phase7.softmax import COMMAND, LUT, SDRAM, append_softmax, softmax, table_bytes
from tools.phase7.fixtures import limit
from tools.phase7.program_limits import validate_program

SEQ = 0x410000
MARK = SEQ + 32
PROGRAM = 0x500000
FILES = {"payload.bin", "input.bin", "commands.bin", "checks.txt", "output.bin", "probabilities.bin"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass
class Fixture:
    row: dict
    files: dict[str, bytes]


def load_fixtures(folder: Path, *, fast=False) -> list[Fixture]:
    """Check the root inventory, each local manifest, payload ABI and both oracles."""
    rows = json.loads((folder / "manifest.json").read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("missing fixture inventory")
    fixtures = []
    names = set()
    for row in rows:
        name = row["name"]
        if name in names or name in ("", ".", "..") or Path(name).name != name:
            raise ValueError("duplicate or invalid fixture name")
        names.add(name)
        path = folder / name
        if json.loads((path / "manifest.json").read_bytes()) != row or set(row["hashes"]) != FILES:
            raise ValueError(f"{name} manifest mismatch")
        files = {k:(path / k).read_bytes() for k in FILES}
        for key, data in files.items():
            if sha(data) != row["hashes"][key]:
                raise ValueError(f"{name} hash mismatch for {key}")
        data, payload, program = (files[k+".bin"] for k in ("input","payload","commands"))
        validate_program(program,row,fast=fast)
        n = {"kws":12, "vww":2}[row["model"]]
        scores, probs = files["output.bin"], files["probabilities.bin"]
        a, b, t = row["output_ext"], row["probability_ext"], row["table_ext"]
        if (n != row["classes"] or len(scores)!=n or len(probs)!=n or
                not data or len(data)!=row["input_bytes"] or len(data)>t or
                len(payload)!=row["payload_bytes"] or len(payload)!=t+LUT.size or
                b<len(payload) or b+n>SDRAM or
                len(program)!=row["command_bytes"] or len(program)!=16*row["command_count"] or
                len(program)<=96):
            raise ValueError(f"{name} invalid fixture size or layout")
        if files["checks.txt"].splitlines() != [f"{a} output.bin".encode(), f"{b} probabilities.bin".encode()]:
            raise ValueError(f"{name} mismatched output locations")
        control = program[:-96]+bytes(16)
        transfers = [r for r in COMMAND.iter_unpack(control) if r[0] & 255 == 1]
        if (not transfers or transfers[-1][1]!=a or
                any(ext+size>t for _,ext,_,size in transfers) or
                sum(r[3] for r in transfers)+LUT.size+n!=row["dma_bytes"] or
                append_softmax(control,t,b,n)!=program):
            raise ValueError(f"{name} invalid command layout")
        table = payload[t:]
        if table!=table_bytes(row["score_scale"]) or softmax(scores,table)!=probs:
            raise ValueError(f"{name} Softmax oracle mismatch")
        fixtures.append(Fixture(row, files))
    return fixtures


def checkpoint(client):
    data = client.read(MARK,8)
    if len(data)!=8 or data[:4]!=b"SMX1":
        raise ValueError("missing Phase 7 Softmax capability")
    return int.from_bytes(data[4:],"little")


def load(client, fixture):
    client.wait_idle(30)
    client.exchange(RESET)
    if checkpoint(client)!=0:
        raise ValueError("stale checkpoint after RESET")
    client.write(SEQ+28,b"\0\0")
    payload = fixture.files["payload.bin"]
    program = fixture.files["commands.bin"]
    start = monotonic()
    client.write_external(0,payload)
    if client.read_external(0,len(payload))!=payload:
        raise ValueError("payload readback mismatch")
    client.write(PROGRAM,program)
    if client.read(PROGRAM,len(program))!=program:
        raise ValueError("command readback mismatch")
    return monotonic()-start


def execute(client, fixture, timer_hz):
    row, files = fixture.row, fixture.files
    data = files["input.bin"]
    started = monotonic()
    client.write_external(0,data)
    if client.read_external(0,len(data))!=data:
        raise ValueError("input readback mismatch")
    # A repeated inference must overwrite the previous probabilities.
    poison = bytes(x^255 for x in files["probabilities.bin"])
    client.write_external(row["probability_ext"],poison)
    if client.read_external(row["probability_ext"],len(poison))!=poison:
        raise ValueError("probability buffer setup mismatch")
    loaded = monotonic()
    client.write(SEQ,b"\x01")
    status = client.wait_idle(30)
    finished = monotonic()
    if status["busy"] or status["error"] or status["protocol_errors"]:
        raise ValueError(f"device or protocol error {status}")
    regs = client.read(SEQ,32)
    if len(regs)!=32 or regs[:8]!=b"\0\0\0\0SEQ4":
        raise ValueError(f"bad sequence status {regs.hex()}")
    total, engine, dma, overlap, index, entry = struct.unpack("<6I",regs[8:])
    score = checkpoint(client)
    if (entry!=0 or index+1!=row["command_count"] or not 0 < score < total < 2**31 or
            min(engine,dma)==0 or overlap>min(engine,dma) or engine+dma-overlap>total or
            (row.get("engine")=="fast" and overlap)):
        raise ValueError(f"invalid timing counters {regs.hex()} score={score}")
    scores = client.read_external(row["output_ext"],row["classes"])
    probs = client.read_external(row["probability_ext"],row["classes"])
    if scores!=files["output.bin"] or probs!=files["probabilities.bin"]:
        raise ValueError(f"output mismatch, scores={scores.hex()} probabilities={probs.hex()}")
    return dict(score_cycles=score,elapsed_cycles=total,engine_cycles=engine,dma_cycles=dma,
                overlap_cycles=overlap,score_ms=score*1000/timer_hz,total_ms=total*1000/timer_hz,
                scores_hex=scores.hex(),probabilities_hex=probs.hex(),seq4_hex=regs.hex(),
                status=status,input_setup_seconds=loaded-started,launch_poll_seconds=finished-loaded,
                input_run_readback_seconds=monotonic()-started)


def memory_test(client):
    """Exercise address bits, line crossing, masks and refresh before loading.

    Uses only scratch SDRAM. The regions are outside the released payloads.
    """
    offsets = [0x080000, 0x100000, 0x200000, 0x400000, SDRAM-256]
    expected = {}
    for i, base in enumerate(offsets):
        data = bytearray((j*47+i*19) & 255 for j in range(256))
        client.write_external(base,bytes(data))
        data[61:71] = bytes(v^255 for v in data[61:71])
        client.write_external(base+61,bytes(data[61:71]))
        expected[base] = data
    sleep(.080)
    for addr, data in expected.items():
        if client.read_external(addr,len(data))!=data:
            raise ValueError(f"SDRAM pattern mismatch at {addr:#x}")


def screen(client, fixtures, timer_hz, stream, *, physical_board, repeats=3, check_ram=False):
    """Record each result immediately. Never repeat an ambiguous launch."""
    client.capabilities()
    client.wait_idle(30)
    if client.read(SEQ+4,4)!=b"SEQ4":
        raise ValueError("missing sequence capability")
    checkpoint(client)
    if fixtures[0].row.get("engine")=="fast":
        # Both builds retain SEQ4. Only the 16 KiB build rejects this read
        # with UART code 4 (address range). Verify it before any writes.
        try:
            client.read(PROGRAM+16384,1)
        except RuntimeError as exc:
            if str(exc)!="device command status 4":
                raise
        else:
            raise ValueError("expected a fast build with 16 KiB command memory")
    if check_ram:
        memory_test(client)
    results = {}
    for fixture in fixtures:
        meta = fixture.row
        name = meta["name"]
        is_stress = name.endswith("-stress")
        load_time = load(client,fixture)
        timed = []
        for trial, kind in enumerate(["stress"] if is_stress else ["warmup"]+["timed"]*repeats):
            record = dict(name=name,kind=kind,trial=trial,physical_board=physical_board,
                          timer_hz=timer_hz,load_verify_seconds=load_time if trial==0 else None)
            try:
                record.update(execute(client,fixture,timer_hz))
            except Exception as exc:
                stream.write(json.dumps(dict(record,failure=str(exc)))+"\n")
                stream.flush()
                raise
            stream.write(json.dumps(record)+"\n")
            stream.flush()
            if kind=="timed":
                timed.append(record)
        result = dict(correct_executions=trial+1,timed_executions=len(timed))
        if timed:
            cycles = [r["elapsed_cycles"] for r in timed]
            result.update(median_score_ms=median(r["score_ms"] for r in timed),
                          mean_score_cycles=mean(r["score_cycles"] for r in timed),
                          mean_cycles=mean(cycles),
                          median_total_ms=median(cycles)*1000/timer_hz,
                          min_cycles=min(cycles),median_cycles=median(cycles),max_cycles=max(cycles),
                          target_cycles=limit(meta["model"],timer_hz))
        results[name]=result
    return results


def original_means(results, timer_hz):
    """Weight each peer input equally. Exclude warmups, local models and stress."""
    summary = {}
    for model,count in (("kws",5),("vww",3)):
        expected = [f"original-{model}-{i or 'pinned'}" for i in range(count)]
        if any(n not in results for n in expected):
            continue
        trials = [results[n] for n in expected]
        cycles = mean(r["mean_cycles"] for r in trials)
        summary[model] = dict(
            inputs=count, timed_runs=sum(r["timed_executions"] for r in trials),
            mean_score_ms=mean(r["mean_score_cycles"] for r in trials)*1000/timer_hz,
            mean_total_ms=cycles*1000/timer_hz, worst_cycles=max(r["max_cycles"] for r in trials),
            target_cycles=limit(model,timer_hz), within_published_target=cycles<=limit(model,timer_hz))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--timer-hz",type=int,required=True,help="sequencer clock in Hz")
    parser.add_argument("--fast",action="store_true",help="require fast programs and the 16 KiB list limit")
    parser.add_argument("--run",action="store_true",help="use an already configured board over UART")
    parser.add_argument("--repeats",type=int,default=3,help="timed launches per non-stress input after one warmup")
    parser.add_argument("--release",type=Path,help="require this release manifest, clock, bitstream and inventory")
    parser.add_argument("--check-ram",action="store_true",help="write and read temporary patterns in SDRAM before inference")
    parser.add_argument("--port")
    parser.add_argument("--bitstream",type=Path)
    args = parser.parse_args()
    if args.repeats<1:
        parser.error("at least one timed launch is required")
    if args.timer_hz<=0 or (args.run and (not args.port or not args.bitstream)):
        parser.error("use a positive timer frequency and supply --port and --bitstream with --run")
    fixtures = load_fixtures(args.fixtures,fast=args.fast)
    image = args.bitstream.read_bytes() if args.bitstream else None
    if image is not None and not image:
        parser.error("empty bitstream")
    summary = dict(status="verified-offline",physical_board=False,timer_hz=args.timer_hz,repeats=args.repeats,
                   memory_screen_requested=args.check_ram,
                   engine="fast" if args.fast else "selected",
                   scope="Short fixture screen. UART cannot verify the loaded bitstream hash.",
                   supplied_bitstream_sha256=sha(image) if image else None,
                   inventory_sha256=sha((args.fixtures / "manifest.json").read_bytes()),
                   fixtures=[f.row for f in fixtures],runner_sha256=sha(Path(__file__).read_bytes()))
    if args.release:
        release = json.loads(args.release.read_bytes())
        images = {release["timer_hz"]:release["bitstream_sha256"]}
        if "diagnostic_27mhz_sha256" in release:
            images[27000000]=release["diagnostic_27mhz_sha256"]
        if (not args.fast or args.timer_hz not in images or
                images[args.timer_hz]!=summary["supplied_bitstream_sha256"] or
                release["inventory_sha256"]!=summary["inventory_sha256"]):
            parser.error("image, programs or elapsed clock differ from the release")
        summary["release_sha256"]=sha(args.release.read_bytes())
    args.output.mkdir(parents=True,exist_ok=True)
    report = args.output / "summary.json"
    raw = args.output / "executions.jsonl"
    if report.exists() or raw.exists():
        parser.error("choose a new output directory to preserve prior evidence")
    if args.run:
        import serial
        summary.update(status="running",physical_board=True,port=args.port,baud=750000)
        report.write_text(json.dumps(summary,indent=2)+"\n")
        try:
            with raw.open("x") as stream, serial.Serial(args.port,750000,timeout=5,write_timeout=5) as uart:
                summary["results"] = screen(BurstTiledClient(uart),fixtures,args.timer_hz,stream,
                                            physical_board=True,repeats=args.repeats,check_ram=args.check_ram)
            summary.update(status="passed",executions_sha256=sha(raw.read_bytes()),
                           original_means=original_means(summary["results"],args.timer_hz))
        except BaseException as exc:
            summary.update(status="failed",error=str(exc))
            raise
        finally:
            report.write_text(json.dumps(summary,indent=2)+"\n")
    else:
        report.write_text(json.dumps(summary,indent=2)+"\n")
    print(f"{summary['status']} {report}")


if __name__=="__main__":
    main()
