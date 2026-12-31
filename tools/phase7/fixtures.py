"""Build four loadable classifier programs and checks, without board access.

The compatibility path reuses the tested 8-lane engine. All outputs are
external byte addresses. The score checkpoint and Softmax run in one launch.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'compiler'), str(ROOT/'tools/phase6'), str(ROOT)]
from quantization import from_range
from tools.phase7.softmax import append_softmax, softmax, table_bytes
from tools.phase6.selected_release import load_manifest, sha, pinned

WORK = ROOT/'work/phase7'
MANIFESTS = ROOT/'benchmarks/manifests'
CMD = struct.Struct('<4I')


def limit(model, timer_hz):
    """Floor the 90% target only after converting to the timer's units."""
    trials, total = {'kws': (15, 4991800), 'vww': (6, 5674394)}[model]
    if not isinstance(timer_hz, int) or timer_hz <= 0:
        raise ValueError('invalid elapsed counter frequency')
    return total * 9 * timer_hz // (10 * trials * 54000000)


def finish(output, name, model, code, payload, data, scores, scale, provenance, *, fast=False):
    classes = {'kws': 12, 'vww': 2}[model]
    if len(scores) != classes:
        raise ValueError('classifier size')
    # Do not alias dynamic activation slots, including ones past payload end.
    copies = [(op, ext, off, n) for op, ext, off, n in CMD.iter_unpack(code) if op & 255 == 1]
    if not copies or copies[-1][0] != 1 or copies[-1][3] != classes:
        raise ValueError('terminal output must be a score store')
    for op, ext, off, n in copies:
        if (op not in (1, 257) or off % 8 or ext % 8 or not n or off + n > (65536 if fast else 32768)
                or ext + n > 8388608):
            raise ValueError('invalid DMA')
    score_addr = copies[-1][1]
    table_addr = (max(len(payload), len(data), *(ext+n for _,ext,_,n in copies))+7) & ~7
    table = table_bytes(scale)
    result_addr = table_addr + len(table)
    probs = softmax(scores, table)
    program = append_softmax(code, table_addr, result_addr, classes)
    if fast and len(program)>16384:
        raise ValueError('fast program exceeds command memory')
    files = {'commands.bin': program, 'input.bin': data, 'output.bin': scores,
             'payload.bin': payload.ljust(table_addr, b'\0') + table,
             'probabilities.bin': probs,
             'checks.txt': f'{score_addr} output.bin\n{result_addr} probabilities.bin\n'.encode()}
    path = output/name
    path.mkdir(parents=True, exist_ok=True)
    for key, value in files.items():
        (path/key).write_bytes(value)
    row = dict(name=name, model=model, source=provenance, classes=classes,
               engine='fast' if fast else 'selected',
               input_bytes=len(data), output_ext=score_addr, probability_ext=result_addr,
               table_ext=table_addr, score_scale=scale, command_bytes=len(program),
               payload_bytes=len(files['payload.bin']), command_count=len(program)//16,
               dma_bytes=sum(n for op, _, _, n in CMD.iter_unpack(program) if op & 255 == 1),
               hashes={k: sha(path/k) for k in sorted(files)})
    (path/'manifest.json').write_text(json.dumps(row, sort_keys=True, indent=2)+'\n')
    return row


def local(output, model, sample='pinned'):
    key = f'{model}-{sample}'
    ref = load_manifest()['fixtures'][key]
    src = ROOT/ref['path']
    for filename, digest in ref['files'].items():
        pinned(src/filename, digest)
    cal = MANIFESTS/f'{model}.calibration.json'
    build = json.loads((MANIFESTS/f'{model}.build.json').read_text())
    pinned(cal, build['calibration_report_sha256'])
    boundary = json.loads((MANIFESTS/f'{model}.boundary.json').read_text())
    q = from_range(*json.loads(cal.read_text())['ranges'][boundary['accelerator_output']])
    return finish(output, 'local-'+key, model,
                  *((src/f'{k}.bin').read_bytes() for k in ('commands', 'payload', 'input', 'output')),
                  q.scale, dict(kind='local', release_fixture=key, calibration=sha(cal)))


def models(model, sample):
    """Return the raw model, compact schedule input, oracle tensors and provenance."""
    from tflite_int8 import load
    from channel_compaction import compact_channels, check_oracles, graph_stats
    from followup_graph import group_channels
    record = json.loads((MANIFESTS/f'{model}.json').read_text())
    spec, = [f for f in record['files'] if f['path'].endswith(
        '/kws_ref_model.tflite' if model == 'kws' else '/vww_96_int8.tflite')]
    path = ROOT/'work/upstream'/spec['path']
    pinned(path, spec['sha256'])
    model_graph = load(path)
    shape = model_graph.tensors[model_graph.inputs[0]].shape
    if sample == 'stress':
        x = np.random.default_rng(6062).integers(-128, 128, shape, dtype=np.int8)
        source = 'random-int8-seed-6062'
    else:
        index = 0 if sample == 'pinned' else int(sample)
        source = f'{model}-{index}.bin'
        x = np.frombuffer((WORK/'inputs'/source).read_bytes(), np.int8).reshape(shape)
    grouped, permutations, _ = group_channels(model_graph)
    reduced, kept, changes, _ = compact_channels(grouped)
    maps = {k: tuple(permutations[k][j] for j in indices) for k, indices in kept.items()}
    oracle = check_oracles(model_graph, reduced, maps, x)
    source_info = dict(kind='upstream', sha256=spec['sha256'], input=source,
                       input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                       original=graph_stats(model_graph), compact=graph_stats(reduced),
                       mapped_layers=len(changes), checked_layers=len(reduced.layers))
    return model_graph, reduced, oracle, source_info


def original(output, model, sample='pinned'):
    from channel_compaction import compile_graph
    _, program, tensors, source = models(model, sample)
    code, payload, schedule = compile_graph(program)
    data = tensors[program.layers[0].output].tobytes()
    scores = tensors[program.outputs[0]].tobytes()
    scale = program.tensors[program.outputs[0]].quantization.scale
    source['schedule'] = schedule['catalogue']
    return finish(output, f'original-{model}-{sample}', model, code, payload,
                  data, scores, scale, source)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=WORK/'fixtures')
    ap.add_argument('--local-only', action='store_true')
    ap.add_argument('--stress', action='store_true')
    args = ap.parse_args()
    result = []
    for m in ('kws', 'vww'):
        for sample in (['pinned', 'stress'] if args.stress else ['pinned']):
            result.append(local(args.output, m, sample))
            if not args.local_only:
                result.append(original(args.output, m, sample))
    (args.output/'manifest.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    for row in result:
        print(row['name'], row['command_count'], 'commands,', row['dma_bytes'], 'DMA bytes')


if __name__ == '__main__':
    main()
