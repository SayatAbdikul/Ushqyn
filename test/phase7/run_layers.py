#!/usr/bin/env python3
"""Check every fast engine result against the independent compact graph.

Run all chained programs by default. The DUT receives only fixture uploads.
The monitor saves its actual result bytes before the oracle runs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.phase7.fixtures import CMD, WORK, models
from tools.phase7.local_models import local_model
from tools.phase7.pack_input import pack_input
from tools.phase7.simulate_bridge import FAST_SOURCES, digest, fixture_info
from integer_reference import coefficients, rounded


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def capture(fixtures, out, seed=6063):
    build = out.resolve()/"build"
    build.mkdir(parents=True,exist_ok=True)
    # Leave the ordinary bridge and all RTL files byte-for-byte unchanged.
    main = "test/phase7/bridge.cpp"
    source = (ROOT/main).read_text()
    hook = "    dut.eval();\n    int out="
    require(source.count(hook)==1, "inspect bridge step before inserting monitor")
    observed = build/"observed_bridge.inc"
    observed.write_text(source.replace(hook,"    dut.eval();\n    if (running) observe();\n    int out="))
    sources = [ROOT/name for name in FAST_SOURCES if name!=main]+[ROOT/"test/phase7/layers.cpp"]
    with (out/"build.log").open("w") as log:
        subprocess.run(["verilator","--cc","--exe","--build","-j","2","--public-flat-rw",
                        "--top-module","phase7_uart_burst_bridge","--Mdir",build,
                        "-Wno-fatal",*sources],stdout=log,stderr=subprocess.STDOUT,check=True)
    executable = build/"Vphase7_uart_burst_bridge"
    runs = out/"runs.jsonl"
    subprocess.run([executable,str(seed),"41",runs,*fixtures],check=True)
    return dict(stall_seed=seed,executable_sha256=digest(executable),
                instrumented_bridge_sha256=digest(observed),
                captured={p.name:digest(p) for p in (runs,out/"runs.jsonl.tiles",out/"runs.jsonl.bin")})


def pixels(tensor):
    return tensor[0].reshape(tensor.shape[1],-1).T


def expected(graph, values, index, first, count):
    """Form bank-order streams including invalid pixel and channel lanes.

    The independent graph oracle supplies every real pixel. An inactive
    spatial lane receives input zero points, leaving only the product-unit
    bias. A nonexistent channel has a zero multiplier. The classifier
    writes the first pixel of each 16-lane block.
    """
    layer = graph.layers[index]
    name = layer.output
    q = graph.tensors[name].quantization
    data = pixels(values[name])[first:first+count]
    require(len(data)==count,"strip outside reference tensor")
    channels = data.shape[1]
    y = np.full(((count+3)//4*4,(channels+3)//4*4),q.zero_point,np.int8)
    y[:count,:channels] = data
    if count%4 and layer.op!="AveragePool":
        p = layer.parameters
        for ch in range(channels):
            y[count:,ch] = rounded(int(p["bias"][ch])*int(p["multiplier"][ch]),
                                   p["shift"][ch],q.zero_point)

    def bank(matrix):
        return matrix.reshape(len(matrix)//4,4,-1,4).transpose(0,2,1,3)

    raw = bank(y).tobytes()
    final = index
    if index+1<len(graph.layers) and graph.layers[index+1].op in ("Relu","Clip"):
        final += 1
        act = graph.layers[final]
        require(act.inputs[0]==name,"nonlinear successor")
        aq = graph.tensors[act.output].quantization
        lo,hi = (q.zero_point,127) if act.op=="Relu" else act.parameters["clip_bounds"]
        m,s = coefficients(q.scale/aq.scale)
        # Apply the independent activation arithmetic to padding lanes too.
        lut = rounded((np.clip(np.arange(-128,128),lo,hi)-q.zero_point)*m,s,aq.zero_point)
        y = lut[y.astype(np.int16)+128]
        np.testing.assert_array_equal(y[:count,:channels],
                                      pixels(values[act.output])[first:first+count])
    written = y[0].tobytes() if layer.op=="Gemm" else bank(y).tobytes()
    return raw,written,final,channels


def compare(stream, expected, context):
    actual = stream.read(len(expected))
    if actual!=expected:
        offset = next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),len(actual))
        raise ValueError(f"{context} byte {offset}, RTL {actual[offset:offset+4].hex()}, "
                         f"oracle {expected[offset:offset+4].hex()}")


METRICS = ("engine_cycles","accepted_beats","bank_retry_cycles","pipeline_wait_cycles",
           "tag_wait_cycles","output_wait_cycles","array_wait_cycles","raw_bytes",
           "write_bytes","logical_bytes","halo_bytes")


def totals(rows):
    return {key:sum(row[key] for row in rows) for key in METRICS}


def verify(folder, run, trace, stream):
    kind,model,sample = folder.name.split("-")
    info = fixture_info(folder,fast=True)
    meta = json.loads((folder/"manifest.json").read_text())
    select = models if kind=="original" else local_model
    _,graph,values,source = select(model,sample)
    require(all(meta["source"].get(k)==v for k,v in source.items()),"source graph mismatch")
    alias = graph.layers[0]
    data = values[graph.inputs[0] if kind=="original" else alias.output].tobytes()
    require(pack_input(data,model,kind)==(folder/"input.bin").read_bytes(),"packed input mismatch")
    require(values[graph.outputs[0]].tobytes()==(folder/"output.bin").read_bytes(),
            "packaged logits differ from integer oracle")
    code = (folder/"commands.bin").read_bytes()
    runs = [pc for pc,cmd in enumerate(CMD.iter_unpack(code)) if cmd[0]==2]
    plan = json.loads((folder/"tiles.json").read_text())
    coverage = {i:np.zeros(len(pixels(values[layer.output])),bool)
                for i,layer in enumerate(graph.layers) if layer.op in ("Conv","AveragePool","Gemm")}
    digest_expected = hashlib.sha256()
    tiles = []
    for pc,desc in zip(runs,plan,strict=True):
        row = json.loads(next(trace))
        index,first = desc["layer"],desc["first"]
        layer = graph.layers[index]
        context = f"{folder.name} tile {len(tiles)} layer {index} starting pixel {first}"
        cfg = bytes.fromhex(desc["config"])
        count = cfg[8]*cfg[9]
        require(row["pc"]==pc and count>0 and int.from_bytes(cfg[16:18],"little")*16==desc["oa"],
                context+" descriptor")
        compare(stream,cfg[:20],context+" loaded descriptor")
        raw,writes,final,channels = expected(graph,values,index,first,count)
        require(len(raw)==row["raw_bytes"]==desc["output"] and len(writes)==row["write_bytes"],
                context+" length")
        compare(stream,raw,context+" raw")
        compare(stream,writes,context+" write")
        digest_expected.update(raw)
        digest_expected.update(writes)
        seen = coverage[index][first:first+count]
        repeats = int(seen.sum())
        seen[:] = True
        tiles.append(dict(**row,layer=index,after_activation=final,first=first,pixels=count,
                          output_base=desc["oa"],retained=desc["retained"],
                          logical_bytes=count*channels,halo_bytes=repeats*channels))

    layers = []
    checked = set()
    for index,seen in coverage.items():
        require(seen.all(),f"missing output pixels from layer {index}")
        rows = [r for r in tiles if r["layer"]==index]
        last = rows[0]["after_activation"]
        checked.update((index,last))
        layers.append(dict(layer=index,op=graph.layers[index].op,after_activation=last,
                           tiles=len(rows),**totals(rows)))
    aliases = sorted(set(range(len(graph.layers)))-checked)
    require(aliases==[0,len(graph.layers)-2] and alias.op in ("Reshape","Transpose") and
            graph.layers[-2].op=="Reshape","unexpected unchecked layers")
    require(values[graph.layers[-2].inputs[0]].tobytes()==values[graph.layers[-2].output].tobytes(),
            "pool to classifier reshape changed values")
    summary = totals(tiles)
    sm_cycles = run["engine_cycles"]-summary["engine_cycles"]
    require(0<sm_cycles<run["elapsed_cycles"]-run["score_cycles"] and not run["overlap_cycles"],
            "inconsistent sequence counters")
    print(folder.name,len(tiles),"tiles",summary["logical_bytes"],"values",
          summary["halo_bytes"],"repeated",flush=True)
    return dict(**info,manifest_sha256=digest(folder/"manifest.json"),
                tile_plan_sha256=digest(folder/"tiles.json"),model_sha256=source["sha256"],
                source_input_sha256=source["input_sha256"],expected_sha256=digest_expected.hexdigest(),
                sequence=run,softmax_cycles=sm_cycles,summary=summary,layout_aliases=aliases,
                checked_compute_and_activation_layers=len(checked),layers=layers,tiles=tiles)


def report_for(base):
    sources = FAST_SOURCES+[
        "test/phase7/layers.cpp","test/phase7/run_layers.py","tools/phase7/simulate_bridge.py",
        "tools/phase7/program_limits.py","tools/phase7/fixtures.py","tools/phase7/pack_input.py",
        "tools/phase7/local_models.py","tools/phase7/softmax.py","tools/phase7/compile_fast.py",
        "tools/phase6/selected_release.py","tools/phase6/followup_graph.py",
        "tools/phase6/channel_compaction.py","compiler/integer_reference.py",
        "compiler/tflite_int8.py","compiler/quantization.py","compiler/static_pipeline.py"]
    return dict(status="running",physical_board=False,engine="fast",
                scope="Fast UART bridge, abstract memory, all scalar results and bank writes",
                manifest_sha256=digest(base/"manifest.json"),
                sources={s:digest(ROOT/s) for s in sources},
                verilator=subprocess.check_output(["verilator","--version"],text=True).strip(),
                definitions=dict(
                    engine_cycles="Tile engine busy cycles, excluding DMA, sequencer and Softmax",
                    logical_bytes="Live output values including repeated halo rows",
                    halo_bytes="Live output values recomputed after a previous strip",
                    raw_bytes="Scalar results before activation, including all padding lanes",
                    write_bytes="All active byte strobes at the bank port, including padding",
                    bank_retry_cycles="Input stalled by partial bank grants",
                    pipeline_wait_cycles="Input stalled by the blocked read pipeline",
                    tag_wait_cycles="Input stalled by a full coefficient queue with read pipeline ready",
                    array_wait_cycles="Array input backpressure, can coincide with pipeline waits",
                    output_wait_cycles="Tile output valid with ready low",
                    expected_sha256="Per tile, pre-activation scalar stream followed by bank write data"))


def check_capture(report, fixtures, out, path):
    with (out/"runs.jsonl.tiles").open() as trace, (out/"runs.jsonl.bin").open("rb") as stream:
        rows = [json.loads(s) for s in (out/"runs.jsonl").read_text().splitlines()]
        results = [verify(f,row,trace,stream) for f,row in zip(fixtures,rows,strict=True)]
        require(not trace.read() and not stream.read(1),"unexpected trailing results")
    require(all(digest(ROOT/name)==sha for name,sha in report["sources"].items()),
            "a monitored source changed during capture")
    report.update(status="passed",results=results,fixtures=len(results),
                  tiles=sum(len(r["tiles"]) for r in results),
                  layers=sum(len(r["layers"]) for r in results),
                  summary=totals([r["summary"] for r in results]))
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(report["fixtures"],"fixtures,",report["tiles"],"tiles passed",path)


def fixture_list(base):
    fixtures = []
    for row in json.loads((base/"manifest.json").read_text()):
        folder = base/row["name"]
        require(json.loads((folder/"manifest.json").read_text())==row,"fixture manifest mismatch")
        fixture_info(folder,fast=True)
        fixtures.append(folder)
    required = {f"{k}-{m}-{s}" for k in ("original","local")
                for m in ("kws","vww") for s in ("pinned","stress")}
    require(required<={p.name for p in fixtures} and len(fixtures)==len(set(fixtures)),
            "need all pinned and stress programs exactly once")
    return fixtures


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures",type=Path,default=WORK/"chained")
    parser.add_argument("--output",type=Path,default=WORK/"layers.json")
    args = parser.parse_args()
    folder = args.output.with_suffix("")
    folder.mkdir(parents=True,exist_ok=True)
    inputs = fixture_list(args.fixtures)
    summary = report_for(args.fixtures)
    args.output.write_text(json.dumps(summary,indent=2)+"\n")
    summary.update(capture(inputs,folder))
    check_capture(summary,inputs,folder,args.output)
