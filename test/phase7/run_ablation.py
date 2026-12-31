#!/usr/bin/env python3
"""Compare a block barrier, overlapped output and two dense lanes.

First run tools/phase7/tile_replay.py with both lane counts. This test
reuses those exact binary schedules and checks both overlapped traces.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work/phase7"
SOURCES = ["rtl/phase7/array.sv", "rtl/phase7/post.sv", "rtl/phase7/banks.sv",
           "test/phase7/ablation.sv", "test/phase7/replay.cpp"]
VARIANTS = {"A": (1, True), "B": (1, False), "C": (2, False)}
HEADER = struct.Struct("<22i")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(path, records):
    """Decode the dimensions that the replay driver uses to count blocks."""
    trace = []
    with path.open("rb") as stream:
        for i, record in enumerate(records):
            h = HEADER.unpack(stream.read(HEADER.size))
            layer, dw, _, ih, iw, oh, ow, kh, kw = h[:9]
            oc, k = h[13:15]
            a, w, p, y = h[-4:]
            if ((layer, bool(dw), k, a, w, p, y) !=
                    tuple(record[key] for key in ("layer", "depthwise", "k", "input_bytes",
                          "weight_bytes", "params_bytes", "output_bytes")) or
                    y != oh*ow*oc or h[16] != record["max_raw_magnitude"]):
                raise ValueError(f"{path} tile {i} disagrees with replay metadata")
            if len(stream.read(a+w+p+y)) != a+w+p+y:
                raise ValueError(f"{path} truncated tile {i}")
            # In these two graphs global pooling uses a full-image depthwise sum.
            pool = dw and oh == ow == 1 and (ih, iw) == (kh, kw)
            kind = "pool" if pool else "depthwise" if dw else "dense"
            trace.append(dict(tile=i, layer=layer, kind=kind, k=k, outputs=y,
                              blocks=((oh*ow+3)//4)*((oc+3)//4), loads=(a+w)//8))
        if stream.read(1):
            raise ValueError(f"{path} has extra tiles")
    return trace


def build(folder, name, lanes, serial, bits):
    directory = folder / f"build-{name}"
    directory.mkdir(parents=True, exist_ok=True)
    # --prefix preserves the class and header expected by unchanged replay.cpp.
    with (folder / f"compile-{name}.log").open("w") as log:
        subprocess.run([
            "verilator", "--cc", "--exe", "--build", "--assert", "-j", "2",
            "--top-module", "phase7_ablation", "--prefix", "Vphase7_tile",
            "--Mdir", directory, f"-GK_LANES={lanes}", f"-GACC_BITS={bits}",
            f"-GSERIAL=1'b{int(serial)}", "-CFLAGS", f"-DLANES={lanes}",
            *(ROOT / src for src in SOURCES),
        ], stdout=log, stderr=subprocess.STDOUT, check=True)
    return directory / "Vphase7_tile"


def tile_counts(row, spec, lanes):
    if any(row[key] != spec[key] for key in ("layer", "outputs", "blocks", "loads")):
        raise ValueError("RTL and schedule dimensions disagree")
    k, blocks = spec["k"], spec["blocks"]
    width = lanes if spec["kind"] == "dense" else 1
    beats = blocks * ((k + width - 1) // width)
    tail = row["cycles"] - row["stalls"] - beats
    if tail < 16:
        raise ValueError("inconsistent issue and output counts")
    return {**spec, **row, "issue_beats": beats, "tail_cycles": tail,
            "issued_slots": 16*width*beats, "terms": row["outputs"]*k,
            "macs": 0 if spec["kind"] == "pool" else row["outputs"]*k}


def totals(rows, lanes):
    keys = ("cycles", "loads", "blocks", "outputs", "stalls", "issue_beats",
            "tail_cycles", "issued_slots", "terms", "macs")
    result = {key: sum(row[key] for row in rows) for key in keys}
    cycles = result["cycles"]
    peak = cycles * 16 * lanes
    return dict(result, pool_terms=result["terms"]-result["macs"],
                peak_slots=peak, issue_fraction=result["issue_beats"]/cycles,
                slot_efficiency=result["terms"]/result["issued_slots"],
                term_utilization=result["terms"]/peak, mac_utilization=result["macs"]/peak,
                macs_per_cycle=result["macs"]/cycles)


def compare(counts):
    a, b, c = (counts[name]["cycles"] for name in VARIANTS)
    return dict(cycles={"A": a, "B": b, "C": c}, saved_A_to_B=a-b, saved_B_to_C=b-c,
                speedup_A_to_B=a/b, speedup_B_to_C=b/c, speedup_A_to_C=a/c)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=WORK / "tile-replay")
    parser.add_argument("--output", type=Path, default=WORK / "ablation.json")
    args = parser.parse_args()
    folder = args.output.resolve().with_suffix("")
    replay = args.replay.resolve()
    artifacts = [replay / filename for filename in ("report.json", "kws.bin", "vww.bin")]
    if folder == replay or args.output.resolve() in artifacts:
        parser.error("use a separate output path to preserve the baseline")
    sources = [*SOURCES, "test/phase7/run_ablation.py", "tools/phase7/tile_replay.py"]

    def fingerprints():
        return ({src: sha(ROOT / src) for src in sources},
                {path.name: sha(path) for path in artifacts})

    hashes, inputs = fingerprints()
    reference = json.loads(artifacts[0].read_text())
    bits = reference["bit_width"]
    schedules = {}
    report = dict(scope=reference["scope"] + ". Timed cycles exclude bank loads.",
                  physical_board=False, replay_matched=["B", "C"],
                  definitions={
                      "macs": "Compact graph weighted MACs, including spatial padding, excluding pooling",
                      "terms": "Weighted MACs plus the global pool input count",
                      "issued_slots": "16 times accepted beats times active lanes, including tail padding",
                      "peak_slots": "Installed multipliers times cycles, including stalls and drain",
                      "mac_utilization": "macs / peak_slots",
                      "term_utilization": "terms / peak_slots",
                      "slot_efficiency": "terms / issued_slots",
                      "cycles": "issue_beats + stalls + tail_cycles, summed across independent tiles",
                  },
                  verilator=subprocess.check_output(["verilator", "--version"], text=True).strip(),
                  bit_width=bits, sources=hashes, inputs=inputs, models={}, variants={}, comparisons={})
    for model in ("kws", "vww"):
        metadata = reference["models"][model]
        if max(r["max_raw_magnitude"] for r in metadata["tiles"]) >= 1 << (bits-1):
            raise ValueError(f"{model} accumulator overflow risk")
        schedules[model] = schedule(replay / f"{model}.bin", metadata["tiles"])
        report["models"][model] = metadata["source"]

    for name, (lanes, serial) in VARIANTS.items():
        executable = build(folder, name, lanes, serial, bits)
        variant = dict(lanes=lanes, multipliers=16*lanes, serial=serial,
                       executable_sha256=sha(executable))
        report["variants"][name] = variant
        for model, specs in schedules.items():
            lines = subprocess.check_output([executable, replay / f"{model}.bin"], text=True)
            rows = [json.loads(line) for line in lines.splitlines()]
            if not serial and rows != reference["variants"][str(lanes)][model]["traces"]:
                raise ValueError(f"{model} {name} differs from the original replay")
            trace = [tile_counts(r, s, lanes) for r, s in zip(rows, specs, strict=True)]
            counts = totals(trace, lanes)
            if counts["macs"] != report["models"][model]["compact"]["logical_macs"]:
                raise ValueError(f"{model} weighted MAC count disagrees with compact graph")
            layers = {}
            for number in sorted({r["layer"] for r in trace}):
                group = [r for r in trace if r["layer"] == number]
                layers[str(number)] = dict(kind=group[0]["kind"], tiles=len(group),
                                           **totals(group, lanes))
            kinds = {kind: totals([r for r in trace if r["kind"] == kind], lanes)
                     for kind in sorted({r["kind"] for r in trace})}
            variant[model] = dict(**counts, layers=layers, kinds=kinds, traces=trace)
            print(name, model, counts["cycles"], "cycles,", counts["outputs"], "outputs,",
                  f'{counts["mac_utilization"]:.2%} MAC utilization', flush=True)

    for model in schedules:
        counts = {name: item[model] for name, item in report["variants"].items()}
        layers = {layer: compare({n: c["layers"][layer] for n, c in counts.items()})
                  for layer in counts["A"]["layers"]}
        kinds = {kind: compare({n: c["kinds"][kind] for n, c in counts.items()})
                 for kind in counts["A"]["kinds"]}
        report["comparisons"][model] = dict(**compare(counts), layers=layers, kinds=kinds)
    if fingerprints() != (hashes, inputs):
        raise ValueError("sources or schedules changed during replay")
    report["status"] = "passed"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
