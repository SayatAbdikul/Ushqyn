"""Check the Tang Nano 20K comparison and screen hypothetical 4x4 compute tiles.

Read-only, standard library only. This counts work, not RTL or board performance.
See docs/research/TINYNPU_COMPARISON.md for model assumptions and exclusions.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "hardware/releases/phase6/selected"
ARCHIVE = ROOT / "docs/research/evidence/phase6/engine-candidate-v2"
BOARD = (ARCHIVE / "portable/matched-v1/artifacts/work/phase6/engine-candidate-rtl-v2"
         / "physical/matched-v1/records.jsonl.gz")
# lc-may/tiny_npu@10052ef84931581ac69cb9e91b2f5b489ada8de2
# P7 trial count, input count, sum of cycles at 54 MHz, tensor/parameter DMA bytes
P7 = {"kws": (15, 5, 4_991_800, 179_044), "vww": (6, 3, 5_674_394, 779_892)}
P7_SHA = "820c368f4008c787b986bed14e18172d42c7e400aee8852daefe19ee26f1aa67"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, sha):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == sha, f"Unexpected contents of {path}")
    return raw


def check_peer(path):
    rows = list(csv.DictReader(verified(path, P7_SHA).decode().splitlines()))
    for model, expected in P7.items():
        runs = [r for r in rows if r["suite"] == "p7_" + model and r["case"].endswith("__p7")]
        for r in runs:
            check(r["result"] == "PASS" and int(r["hz"]) == 54_000_000, r["case"])
            check(int(r["cycles"]) == int(r["fetch"]) + int(r["exec"]) + int(r["commands"]),
                  "P7 cycle counters disagree")
            check(4 * (int(r["reads"]) + int(r["writes"])) == int(r["dma_bytes"]) == expected[3],
                  "P7 DMA counters disagree")
        counts = Counter(r["case"] for r in runs)
        check((len(runs), len(counts), sum(int(r["cycles"]) for r in runs)) == expected[:3]
              and len(set(counts.values())) == 1, f"Unexpected P7 trials for {model}")
        print(f"Verified {model} P7 mean {mean(int(r['cycles']) for r in runs):,.2f} cycles")


def ceildiv(n, d):
    return (n + d - 1) // d


def local_bounds(r, sram, known):
    """Bound live bytes for one convolution and signed sums for every prefix."""
    d = r["descriptor"]
    channels, k = d["output_c"], d["count"]
    pixels = d["outputs"] // channels

    def feature_bytes(p, c):
        # Four pixel banks, each with a word of four channels at a time.
        return 16 * ceildiv(p, 4) * ceildiv(c, 4)

    live = feature_bytes(d["input_h"] * d["input_w"], d["input_c"])
    live += feature_bytes(pixels, channels)
    if r["family"] == "general_conv":
        live += feature_bytes(pixels, k)
    weights = 4 * ceildiv(channels, 4) * 2 * ceildiv(k, 2)
    raw_max = biased_max = 0
    for channel in range(channels):
        w = d["weight"] + channel * d["row_stride"]
        b = d["params"] + channel * 16
        check(all(known[w:w+k]) and all(known[b:b+4]), "Expected immutable parameters")
        row = struct.unpack_from(f"<{k}b", sram, w)
        bias, = struct.unpack_from("<i", sram, b)
        bound = 128 * sum(abs(x) for x in row)
        raw_max = max(raw_max, bound)
        biased_max = max(biased_max, bound + abs(bias))
    return live, weights, raw_max, biased_max


def trace(model, release, archive):
    """Match the pre-co-issue profile to the released RUNs, without evaluating tensors."""
    fixture = release["fixtures"][model + "-pinned"]
    folder = ROOT / fixture["path"]
    code, payload = (verified(folder / f, fixture["files"][f]) for f in ("commands.bin", "payload.bin"))
    name = f"work/phase6/engine-profile-v1/final/{model}-s0-enriched.json"
    entry, = [v for v in archive.values() if v.get("workspace_path") == name]
    raw = gzip.decompress(verified(ARCHIVE / entry["archive"], entry["archive_sha256"]))
    check(hashlib.sha256(raw).hexdigest() == entry["sha256"], name)
    profile = json.loads(raw)
    ops = [r for r in profile["descriptors"] if r["opcode"]]
    sram = bytearray(release["scratchpad_bytes"])
    known = bytearray(len(sram))
    # Input and intermediate activation data are unknown. Track immutable loads only.
    # Both releases place the activations below the first immutable address.
    schedule = json.loads(verified(folder / "schedule.json", fixture["files"]["schedule.json"]))
    if model == "vww":
        first_constant = schedule["components"][0]["immutable_external_base"]
    else:
        first_constant = 2 * schedule["final_output"]["ext"]
    immutable = bytearray(len(payload))
    immutable[first_constant:] = b"\1" * (len(payload) - first_constant)
    bounds = []
    transfers = Counter()
    run = 0
    for i, (op, flags, _, a, b, n) in enumerate(struct.iter_unpack("<BBHIII", code)):
        if op == 1:
            check(a + n <= len(payload) and b + n <= len(sram), "Unexpected DMA extent")
            transfers["read" if flags else "write"] += n
            if flags:
                transfers["constant_reads"] += sum(immutable[a:a+n])
                sram[b:b+n] = payload[a:a+n]
                known[b:b+n] = immutable[a:a+n]
            else:
                immutable[a:a+n] = bytes(n)
        elif op == 2:
            r = ops[run]
            check(all(known[a:a+64]), "Expected immutable descriptor")
            check((r["command"], r["pc"], r["descriptor_hex"]) == (i, a, sram[a:a+64].hex()),
                  f"Profile mismatch at command {i}")
            if r["opcode"] in (4, 6):
                bounds.append(local_bounds(r, sram, known))
            d = r["descriptor"]
            known[d["output"]:d["output"]+d["outputs"]] = bytes(d["outputs"])
            run += 1
    check(run == len(ops), "Unmatched RUN")
    # The chosen engine saves one state per prior cached weight hit on this trace.
    groups = Counter()
    for r in profile["descriptors"]:
        groups[r["family"]] += r["engine_cycles"] - r["weight_hit"]
    check(sum(groups.values()) == fixture["native_expected"]["0"]["engine_cycles"],
          "Profile adjustment no longer matches the selected fixed-RAM simulation")
    return ops, transfers, groups, len(code) // 16, tuple(map(max, zip(*bounds)))


def tile_cost(ops, groups, commands, k_lanes, post_lanes, gap, overlap=True):
    """Count one 4-pixel x 4-output tile at a time. Keep the current pool and FC."""
    cost = Counter(commands=commands * 6, tail=groups["gemm"] + groups["avgpool"] + groups["halt"])
    for r in ops:
        if r["opcode"] not in (4, 6):
            continue
        d = r["descriptor"]
        channels = d["output_c"]
        pixels = d["outputs"] // channels
        k = d["count"]
        check(pixels * channels * k == r["useful_macs"], "Reduction geometry changed")
        if r["opcode"] == 6:
            # Depthwise does not pair K. Row tails are separate. Stride 2 reads
            # two groups to avoid hitting the same pixel bank twice per clock.
            w = (d["input_w"] + d["pad_left"] + d["pad_right"] - d["kernel_w"]) // d["stride_w"] + 1
            check(pixels % w == 0, "Incomplete row")
            blocks = (pixels // w) * ceildiv(w, 4) * ceildiv(channels, 4)
            dot = k * d["stride_w"]
        else:
            blocks = ceildiv(pixels, 4) * ceildiv(channels, 4)
            dot = ceildiv(k, k_lanes)
            if r["family"] == "general_conv":
                cost["patch"] += pixels * k  # one local byte per tick, reused over outputs
        cost["setup"] += 64 + 2 * channels + (320 if d["flags"][0] & 1 else 0)
        cost["dot"] += blocks * dot
        cost["gaps"] += blocks * gap
        emit = ceildiv(16, post_lanes)  # charge invalid tail slots too
        # A snapshot frees the accumulator. The final block always drains.
        cost["post"] += emit + (blocks - 1) * (max(0, emit - dot - gap) if overlap else emit)
    return cost


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--p7-board", type=Path, help="Optional upstream npu_p7_board.csv to verify")
    p.add_argument("--mhz", type=float, default=54, help="Assumed new compute clock")
    p.add_argument("--gap", type=int, default=4, help="Non-issue cycles per block")
    args = p.parse_args()
    if not math.isfinite(args.mhz) or args.mhz <= 0 or args.gap < 0:
        p.error("Use positive MHz and a nonnegative gap")
    if args.p7_board:
        check_peer(args.p7_board)
    release = json.loads((RELEASE / "manifest.json").read_bytes())
    archive = json.loads((ARCHIVE / "manifest.json").read_bytes())["artifacts"]
    with gzip.open(BOARD) as f:
        rows = list(map(json.loads, f))
    for model, (n, _, total, peer_bytes) in P7.items():
        ops, transfers, groups, commands, bounds = trace(model, release, archive)
        runs = [r for r in rows if r["model"] == model and r["kind"] == "timed"]
        check(len(runs) == 3 and all(r["bitstream_sha256"] == release["bitstream"]["sha256"]
              and r["expected_hex"] == r["output_hex"] for r in runs), "Unexpected board trial")
        cycles = median(r["elapsed_cycles"] for r in runs)
        check(cycles == release["board_medians"][model]["cycles"], "Board median changed")
        dma_ms = median(r["dma_cycles"] for r in runs) * 1000 / release["clock_hz"]
        peer_ms = total / n / 54000
        target = peer_ms * args.mhz * 1000
        dma = dma_ms * args.mhz * 1000
        issues = sum(r["categories"].get("arithmetic_issue", 0) for r in ops)
        macs = sum(r["useful_macs"] for r in ops)
        print(f"\n{model.upper()}  P7 {peer_ms:.6f} ms, {peer_bytes:,} B. Selected median {cycles:,} cycles")
        print(f"Scheduled {macs:,} MACs, {issues:,} issue cycles. {len(ops)} RUNs, {commands} commands")
        print(f"DMA {transfers['read']:,} B read (includes {transfers['constant_reads']:,} B immutable), "
              f"{transfers['write']:,} B written, {dma_ms:.6f} ms busy")
        print(f"Inferred engine cycles, fixed RAM: {dict(groups)}")
        live, weights, acc, biased = bounds
        print(f"Conv maxima: {live:,} B local activations and patches, {weights:,} B weights per RUN")
        print(f"Prefix absolute bounds: {acc:,} before bias ({acc.bit_length()+1} signed bits), "
              f"{biased:,} including bias ({biased.bit_length()+1} signed bits)")
        print(f"At {args.mhz:g} MHz, {target:,.1f} cycles to tie. Full old DMA time costs {dma:,.1f}.")
        print("Hypotheses only. Charge the full previous DMA time with no compute overlap.")
        for pair, q, overlap in ((1, 1, False), (1, 1, True), (1, 2, True), (2, 1, True), (2, 2, True)):
            cost = tile_cost(ops, groups, commands, pair, q, args.gap, overlap)
            local = sum(cost.values())
            mode = "overlap" if overlap else "serial "
            print(f"{16*pair} lanes Q{q} {mode}: {dict(cost)} = {local:,} local, "
                  f"{(local+dma)/(1000*args.mhz):.3f} ms incl. DMA, "
                  f"{target-dma-local:+,.0f} cycles to tie")


if __name__ == "__main__":
    main()
