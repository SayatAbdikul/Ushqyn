"""Compile the selected release's source graphs and check its four fixtures.

Use --source with a directory containing the four Phase 4 model and
calibration files to populate work/phase4 in a new checkout. The source
hashes come from the committed Phase 4 fixture manifests.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'compiler'), str(ROOT/'tools/phase6'), str(ROOT)]
from channel_compaction import check_oracles, compact_channels, graph_stats
from followup_graph import group_channels
from static_pipeline import compile_static
from tools.phase6.selected_release import load_manifest, pinned, sha


def model_files(model, source=None):
    if model not in ('kws', 'vww'):
        raise ValueError('unsupported local model')
    meta = json.loads((ROOT/f'docs/research/evidence/phase4/real-{model}-fixture.json').read_text())
    dest = ROOT/'work/phase4'
    files = []
    for suffix, key in [('logits.onnx', 'source_onnx_sha256'),
                        ('calibration-rebased.json', 'calibration_sha256')]:
        path = dest/f'{model}-{suffix}'
        if source is not None and not path.exists():
            candidate = Path(source)/path.name
            pinned(candidate, meta[key])
            dest.mkdir(exist_ok=True, parents=True)
            with candidate.open('rb') as src, path.open('xb') as out:
                shutil.copyfileobj(src, out)
        pinned(path, meta[key])
        files.append(path)
    return files


def local_model(model, sample):
    """Return the original Program, compact Program, oracle values and provenance."""
    if sample not in ('pinned', 'stress'):
        raise ValueError('expected a pinned or stress release fixture')
    path, calibration = model_files(model)
    program = compile_static(onnx.load(path), json.loads(calibration.read_text()))
    key = f'{model}-{sample}'
    fixture = load_manifest()['fixtures'][key]
    folder = ROOT/fixture['path']
    for name in ('input.bin', 'output.bin'):
        pinned(folder/name, fixture['files'][name])
    first, = program.inputs
    alias = program.layers[0]
    raw = np.fromfile(folder/'input.bin', np.int8).reshape(program.tensors[alias.output].shape)
    if alias.op == 'Transpose':
        x = raw.transpose(np.argsort(alias.attributes['perm']))
    elif alias.op in ('Reshape', 'Identity'):
        x = raw.reshape(program.tensors[first].shape)
    else:
        raise ValueError('unexpected release input layout')
    grouped, permutations, _ = group_channels(program)
    reduced, kept, changes, _ = compact_channels(grouped)
    maps = {name: tuple(permutations[name][j] for j in indices) for name, indices in kept.items()}
    values = check_oracles(program, reduced, maps, x)
    if (values[alias.output].tobytes() != raw.tobytes() or
            values[reduced.outputs[0]].tobytes() != (folder/'output.bin').read_bytes()):
        raise ValueError(f'{key}: release tensor mismatch')
    source = dict(kind='local', release_fixture=key, sha256=sha(path),
                  calibration_sha256=sha(calibration), input=str((folder/'input.bin').relative_to(ROOT)),
                  input_sha256=fixture['files']['input.bin'], output_sha256=fixture['files']['output.bin'],
                  original=graph_stats(program), compact=graph_stats(reduced),
                  mapped_layers=len(changes), checked_layers=len(reduced.layers))
    return program, reduced, values, source


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='archived work/phase4 directory')
    args = parser.parse_args()
    for model in ('kws', 'vww'):
        model_files(model, args.source)
        for sample in ('pinned', 'stress'):
            _, graph, values, source = local_model(model, sample)
            print(source['release_fixture'], len(graph.layers), 'layers checked, logits',
                  values[graph.outputs[0]].tobytes().hex())
