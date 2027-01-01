"""Compile an ordered sequence of signed NHWC inputs and run the selected protocol."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from compiler.phase16.api import compile_model, export
from compiler.phase16.emit import write_fixture
from compiler.phase16.lower import require
from compiler.phase16.reference import probabilities
from . import board, simulate


def prepare(model, raw_inputs, folder, *, stream=False):
    """One new model upload per retained session. Prime on the first real input."""
    require(len(raw_inputs) > 0, 'empty input list')
    count = 'stream' if stream else len(raw_inputs)
    g,b,log = compile_model(model, runs=count)
    folder = Path(folder)
    selected = export(folder/'default',g,b,count,log)['decision']
    session = selected['selected']=='retained'
    paths = []
    for i,x in enumerate(raw_inputs):
        mode = ('warm' if i else 'prime') if session else 'cold'
        if isinstance(x, np.ndarray) and x.shape == b.graph.input.shape[1:]:
            x = x[None]
        paths.append(write_fixture(folder/'inputs'/f'{i}-{mode}',g,b,mode,x))
    return g,selected,paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('inputs',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stream',action='store_true',help='optimize for steady-state operation')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--simulate',action='store_true')
    group.add_argument('--port',help='explicit hardware run on this serial port')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    graph,decision,paths = prepare(args.model,[f.read_bytes() for f in args.inputs],args.out,stream=args.stream)
    session = decision['selected']=='retained'
    start = perf_counter()
    if args.simulate:
        rows = simulate.run(paths,session=session)
        for r in rows:
            if not r['probabilities_hex']:
                r['probabilities_hex'] = probabilities(graph,bytes.fromhex(r['scores_hex'])).hex()
                r['host_softmax'] = True
    else:
        rows = board.run(paths,port=args.port,session=session)
    report = dict(decision=decision, wall_seconds=perf_counter()-start, records=rows)
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(decision), args.out/'results.json')


if __name__ == '__main__':
    main()
