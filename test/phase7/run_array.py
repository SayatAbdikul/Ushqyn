"""Test the array, output pipeline and banked tile with Verilator."""
import argparse
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def run(path, unit, files, parameters=(), macros=()):
    top = "phase7_" + unit
    flags = ["-CFLAGS", " ".join("-DPHASE7_" + name for name in macros)] if macros else []
    subprocess.run([
        "verilator", "--cc", "--exe", "--build", "-j", "2",
        "--top-module", top, "--Mdir", path, *parameters, *flags,
        *(ROOT / "rtl/phase7" / name for name in files),
        ROOT / "test/phase7" / f"{unit}_test.cpp",
    ], cwd=ROOT, stdout=subprocess.DEVNULL, check=True)
    subprocess.run([path / f"V{top}"], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--post-only", action="store_true")
    mode.add_argument("--tile-only", action="store_true")
    args = parser.parse_args()
    base = ROOT / "work/phase7"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=base, prefix="array-test-") as folder:
        output = Path(folder)
        if not args.post_only:
            for k, depth in [(1, 2048), (2, 2048), (2, 1024)]:
                run(output / f"tile-k{k}-w{depth}", "tile", ["array.sv", "post.sv", "banks.sv"],
                    [f"-GK_LANES={k}", f"-GWEIGHT_DEPTH={depth}"], [f"K={k}", f"DEPTH={depth}"])
        if args.tile_only:
            return
        run(output / "post", "post", ["post.sv"])
        if args.post_only:
            return
        for k, width, overlap in [(1, 21, 1), (2, 21, 1), (1, 32, 1), (2, 32, 1),
                                  (1, 21, 0), (2, 21, 0)]:
            run(output / f"k{k}-a{width}-o{overlap}", "array", ["array.sv"],
                [f"-GK_LANES={k}", f"-GACC_BITS={width}", f"-GOVERLAP=1'b{overlap}"],
                [f"K={k}", f"BITS={width}", f"OVERLAP={overlap}"])


if __name__ == "__main__":
    main()
