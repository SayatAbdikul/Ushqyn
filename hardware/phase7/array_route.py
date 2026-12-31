"""Route Phase 7 arithmetic probes. No board operations.

The probe includes a shift chain to put all operand/control fields in
registers and a registered parity sink to retain the output. The 54 MHz
constraint tests internal paths. This wrapper has no PLL or application I/O.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RTL = ROOT / "rtl/phase7/array.sv"
CST = ROOT / "hardware/phase4_sdram/tiled_host.cst"
GOWIN = Path("/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE")

ARRAY = """module array_probe(
    input wire sys_clk, reset_button, uart_rx_pin,
    output logic uart_tx_pin, output logic [5:0] led
);
    logic [261:0] bits;
    wire ready, valid, busy;
    wire [3:0] idx;
    wire signed [31:0] result;
    always @(posedge sys_clk) begin
        bits <= {bits[260:0],uart_rx_pin};
        uart_tx_pin <= ^result;
        led <= {ready,valid,busy,^idx,idx[0],result[31]};
    end
    phase7_array #(.K_LANES(LANES), .ACC_BITS(WIDTH), .OVERLAP(1)) dut (
        .clk(sys_clk), .rst_n(!reset_button), .flush(bits[261]),
        .in_valid(bits[260]), .in_ready(ready), .in_first(bits[259]),
        .in_last(bits[258]), .in_depthwise(bits[257]), .out_ready(bits[256]),
        .in_dw(bits[255:128]), .in_x(bits[127:64]), .in_w(bits[63:0]),
        .out_valid(valid), .out_index(idx), .out_sum(result), .busy(busy));
endmodule
"""

POST = """module array_probe(
    input wire sys_clk, reset_button, uart_rx_pin,
    output logic uart_tx_pin, output logic [5:0] led
);
    logic [111:0] bits;
    wire ready, valid;
    wire signed [7:0] result;
    always @(posedge sys_clk) begin
        bits <= {bits[110:0],uart_rx_pin};
        uart_tx_pin <= ^result;
        led <= {ready,valid,result[3:0]};
    end
    phase7_post dut (
        .clk(sys_clk), .rst_n(!reset_button), .flush(bits[111]),
        .in_valid(bits[110]), .in_ready(ready), .out_ready(bits[109]),
        .in_zp(bits[108:101]), .in_shift(bits[100:95]),
        .in_multiplier({1'b0,bits[94:64]}), .in_bias(bits[63:32]),
        .in_sum(bits[31:0]), .out_valid(valid), .out_value(result));
endmodule
"""

TILE = """module array_probe(
    input wire sys_clk, reset_button, uart_rx_pin,
    output logic uart_tx_pin, output logic [5:0] led
);
    logic [559:0] bits;
    wire ready, valid, busy, loading;
    wire [3:0] idx;
    wire [7:0] result;
    wire [63:0] mem_data;
    always @(posedge sys_clk) begin
        bits <= {bits[558:0],uart_rx_pin};
        uart_tx_pin <= ^result;
        led <= {ready,valid,busy,loading,^idx,^mem_data};
    end
    phase7_tile #(.K_LANES(LANES), .ACC_BITS(WIDTH), .WEIGHT_DEPTH(DEPTH), .OVERLAP(1)) dut (
        .clk(sys_clk), .rst_n(!reset_button), .flush(bits[473]),
        .in_valid(bits[472]), .in_ready(ready), .in_first(bits[471]),
        .in_last(bits[470]), .in_depthwise(bits[469]), .out_ready(bits[468]),
        .in_bias(bits[127:0]), .in_multiplier(bits[255:128]),
        .in_shift(bits[279:256]), .in_zp(bits[311:280]),
        .in_a_addr(bits[363:312]), .in_w_addr(bits[375:364]),
        .in_offset(bits[377:376]), .in_mask(bits[381:378]), .in_pad(bits[389:382]),
        .load_data(bits[453:390]), .load_addr(bits[465:454]),
        .load_valid(bits[466]), .load_weight(bits[467]), .load_ready(loading),
        .mem_req(bits[474]), .mem_wr(bits[475]), .mem_addr(bits[487:476]),
        .mem_wdata(bits[551:488]), .mem_wstrb(bits[559:552]), .mem_rdata(mem_data),
        .out_valid(valid), .out_index(idx), .out_value(result), .busy(busy));
endmodule
"""

SDC = """create_clock -name core -period 18.518 -waveform {0 9.259} [get_ports {sys_clk}]
set_false_path -from [get_ports {reset_button}]
set_false_path -from [get_ports {uart_rx_pin}]
set_false_path -to [get_ports {uart_tx_pin}]
set_false_path -to [get_ports {led*}]
"""


def metrics(build):
    pnr = build / "array_probe/impl/pnr"
    report = (pnr / "array_probe.rpt.txt").read_text()
    timing = (pnr / "array_probe_tr_content.html").read_text()
    result = {key:float(value) for key,value in
              re.findall(r"^\s*(CLS|Logic|Register|DSP|BSRAM)\s*\|\s*([\d.]+)/", report, re.M)}
    constraint, actual = re.search(r"<td>([\d.]+)\(MHz\)</td>\s*<td[^>]*>([\d.]+)\(MHz\)</td>",
                                   timing).groups()
    result.update(target_mhz=float(constraint), routed_mhz=float(actual))
    for kind in ("Setup", "Hold"):
        result[kind] = int(re.search(rf"Numbers of {kind} Violated Endpoints</td>\s*<td[^>]*>(\d+)",
                                     timing)[1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gowin", type=Path, default=GOWIN)
    parser.add_argument("--lanes", type=int, choices=[1, 2], nargs="+", default=[1, 2])
    parser.add_argument("--bits", type=int, choices=[21, 32], nargs="+", default=[21, 32])
    parser.add_argument("--weight-depth", type=int, choices=[1024,2048], default=2048)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--post", action="store_true", help="Only probe the output pipeline")
    mode.add_argument("--tile", action="store_true", help="Probe banks + array + output pipeline")
    args = parser.parse_args()
    env = dict(os.environ, DYLD_FRAMEWORK_PATH=str(args.gowin / "lib"),
               DYLD_LIBRARY_PATH=str(args.gowin / "lib"))
    base = ROOT / "work/phase7"
    base.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(dir=base, prefix="array-route-"))
    post = RTL.with_name("post.sv")
    sources = [RTL, post, RTL.with_name("banks.sv")] if args.tile else [post if args.post else RTL]
    add_rtl = "\n".join(f"add_file {{{source}}}" for source in sources)
    report = {"rtl_sha256": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              "board_tested": False, "probes": {}}
    print(folder, report["rtl_sha256"], flush=True)
    template = TILE.replace("(DEPTH)", f"({args.weight_depth})") if args.tile else ARRAY
    if args.tile:
        report["weight_words_per_bank"] = args.weight_depth
    probes = {"post": POST} if args.post else {
        f"k{k}-a{width}": template.replace("(LANES)", f"({k})").replace("(WIDTH)", f"({width})")
        for width in args.bits for k in args.lanes
    }
    for name, source in probes.items():
        build = folder / name
        build.mkdir()
        (build / "array_probe.sv").write_text(source)
        (build / "core.sdc").write_text(SDC)
        script = build / "route.tcl"
        script.write_text(f"""create_project -name array_probe -dir [pwd] -pn GW2AR-LV18QN88C8/I7 -device_version C
set_device -device_version C GW2AR-LV18QN88C8/I7
{add_rtl}
add_file {{{build}/array_probe.sv}}
add_file {{{CST}}}
add_file {{{build}/core.sdc}}
set_option -top_module array_probe
set_option -verilog_std sysv2017
set_option -output_base_name array_probe
run all
exit
""")
        log = build / "route.log"
        with log.open("w") as out:
            result = subprocess.run([args.gowin / "bin/gw_sh", script], cwd=build,
                                    env=env, stdout=out, stderr=subprocess.STDOUT)
        print(build.name, log, result.returncode, flush=True)
        if result.returncode or not list(build.rglob("*.tr.html")):
            raise SystemExit(log.read_text(errors="replace")[-1600:])
        if any(hashlib.sha256(p.read_bytes()).hexdigest() != report["rtl_sha256"][p.name] for p in sources):
            raise SystemExit("RTL changed during routing")
        row = metrics(build)
        print(row, flush=True)
        report["probes"][name] = row
        (folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
