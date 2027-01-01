"""Compare logical INT8 results to LiteRT on identical signed input bytes.

LiteRT and the FPGA arithmetic contract use different rounding policies.
Report discrepancies separately from exact checks against the RTL.
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from compiler.phase16.importer import import_model
from compiler.phase16.reference import logits_batch, probabilities
from tools.phase16.models import evaluate_litert, inventory, load_examples, model_path
from tools.phase7.reference import model_path as upstream_path

ROOT = Path(__file__).resolve().parents[2]


def _examples(name):
    inputs, labels, ids = load_examples(name)
    if name in ('kws', 'vww'):
        path = upstream_path(name)
        digest = json.loads((ROOT/'benchmarks/manifests'/f'{name}.inventory.json').read_bytes())['sha256']
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'{name}: unexpected upstream model')
        return path, import_model(path), inputs, labels, ids, None
    path = model_path(name)
    row, = (m for m in inventory() if m['name'] == name)
    return path, import_model(path), inputs, labels, ids, row['litert_probabilities_sha256']


def compare(name):
    """Report class decisions and all probability codes using LiteRT BUILTIN_REF."""
    path, graph, inputs, labels, ids, expected = _examples(name)
    actual = evaluate_litert(path.read_bytes(), inputs)
    digest = sha256(actual.tobytes()).hexdigest()
    if expected and digest != expected:
        raise ValueError(f'{name}: reference probabilities changed since training')
    scores = np.vstack([logits_batch(graph, inputs[i:i+32]) for i in range(0, len(inputs), 32)])
    codes = np.stack([np.frombuffer(probabilities(graph, x), np.int8) for x in scores])
    if actual.shape != codes.shape or actual.dtype != np.int8:
        raise ValueError(f'{name}: unexpected LiteRT output shape or dtype')
    delta = np.abs(actual.astype(np.int16) - codes)
    lite, predicted = actual.argmax(axis=1), codes.argmax(axis=1)
    disagreements = [dict(id=str(ids[i]), label=int(labels[i]), litert=int(lite[i]),
                          q20=int(predicted[i]), logits=scores[i].tolist(),
                          litert_codes=actual[i].tolist(), q20_codes=codes[i].tolist())
                     for i in np.flatnonzero(lite != predicted)]
    result = dict(model=name, model_sha256=graph.provenance['source_sha256'],
                  inputs_sha256=sha256(inputs.tobytes()).hexdigest(),
                  population=len(inputs), classes=actual.shape[1],
                  split='evaluation',
                  litert_probabilities_sha256=digest,
                  q20_probabilities_sha256=sha256(codes.tobytes()).hexdigest(),
                  argmax_disagreements=len(disagreements), disagreements=disagreements,
                  unequal_vectors=int(np.any(delta, axis=1).sum()),
                  unequal_codes=int(np.count_nonzero(delta)),
                  max_code_error=int(delta.max()), mean_absolute_code_error=float(delta.mean()),
                  litert_correct=int((lite == labels).sum()),
                  q20_correct=int((predicted == labels).sum()),
                  logits_correct=int((scores.argmax(axis=1) == labels).sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='*', help='default is every model in the manifest plus KWS and VWW')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    names = args.models or ['kws', 'vww', *(m['name'] for m in inventory())]
    report = dict(litert=version('ai-edge-litert'), resolver='BUILTIN_REF',
                  physical_board=False, official_benchmark_certified=False,
                  comparisons=[compare(name) for name in names])
    text = json.dumps(report, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
