"""Compile one model. Optionally measure finalists on a separate calibration partition."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from compiler.phase16.api import compile_model, export
from compiler.phase16.emit import emit, write_fixture
from compiler.phase16.lower import require
from compiler.phase16.scheduler import POLICIES, choose, search
from compiler.phase16.verify import verify


def tune(graph, default, runs, calibration, folder, *, budget=3, samples=2, simulate=None):
    """The only data argument is calibration. No dependency on the evaluation harness."""
    require(1 <= budget <= 8 and 2 <= samples <= 32, 'use 1..8 candidates and 2..32 examples')
    if calibration is None:
        return default, dict(status='no calibration', tested=0)
    require(len(calibration) >= samples, 'insufficient calibration data')
    raw = [x.tobytes() if isinstance(x, np.ndarray) else x for x in calibration[:samples]]
    require(len(set(raw)) == len(raw), 'duplicate calibration example')
    if simulate is None:
        from tools.phase16.simulate import run as simulate
    start = perf_counter()
    target = default.graph
    shortlist = [default]
    options = search(target, runs=runs)
    for plan in options + [search(target, runs=runs, policy='double')[0]]:
        if len(shortlist) >= budget:
            break
        try:
            b = verify(emit(target, plan))
        except ValueError:
            continue
        if all(b.digest() != prev.digest() for prev in shortlist):
            shortlist.append(b)
    log = []
    for i,b in enumerate(shortlist):
        base = Path(folder)/str(i)
        def measure(modes, session):
            fixtures = [write_fixture(base/f'{j}-{mode}', graph,b,mode,x)
                        for j,(mode,x) in enumerate(zip(modes, raw, strict=True))]
            rows = simulate(fixtures,session=session)
            require(len(rows) == samples and all(r['status'] == 'passed' for r in rows),
                    'missing or invalid calibration results')
            return [r['elapsed_cycles'] for r in rows]
        cold = measure(['cold']*samples,False)
        costs = dict(cold=sum(cold)/len(cold), prime=0, warm=0)
        retained = []
        if runs != 1 and b.plan.reserve:
            retained = measure(['prime']+['warm']*(samples-1), True)
            costs.update(prime=retained[0],warm=sum(retained[1:])/(samples-1))
        decision = choose(costs, runs, bool(retained))
        log.append(dict(hashes=b.digest(), cold=cold, retained=retained, decision=decision))
    selected = min(range(len(log)),key=lambda i: log[i]['decision']['cycles'])
    return shortlist[selected], dict(status='measured', wall_seconds=perf_counter()-start,
        tested=len(log), selected=selected, candidates=log, decision=log[selected]['decision'],
        calibration_sha256=[sha256(x).hexdigest() for x in raw])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--runs',default='1')
    parser.add_argument('--policy',choices=POLICIES,default='full')
    parser.add_argument('--input',type=Path,help='optional raw signed NHWC input for a checked fixture')
    parser.add_argument('--calibration',type=Path,help='optional calibration.npz with INT8 inputs')
    parser.add_argument('--budget',type=int,default=3)
    args = parser.parse_args()
    runs = 'stream' if args.runs == 'stream' else int(args.runs)
    start = perf_counter()
    g,b,log = compile_model(args.model, runs=runs, policy=args.policy)
    report = export(args.out/'default', g,b,runs,log)
    runtime = dict(compile_seconds=perf_counter()-start)
    decision = report['decision']
    if args.calibration:
        if args.calibration.is_file():
            with np.load(args.calibration, allow_pickle=False) as npz:
                x = npz['inputs']
                require(x.dtype == np.int8 and x.shape[1:] == b.graph.input.shape[1:], 'wrong calibration format')
                tuned, tuning = tune(g,b,runs,x,args.out/'calibration',budget=args.budget)
            runtime['tuning_seconds'] = tuning.pop('wall_seconds')
            export(args.out/'tuned',g,tuned,runs,tuning)
            decision = tuning['decision']
            b = tuned
        else:
            runtime['tuning'] = 'missing calibration, using default'
    if args.input:
        for mode in b.programs:
            write_fixture(args.out/'fixtures'/mode,g,b,mode,args.input.read_bytes())
    (args.out/'runtime.json').write_text(json.dumps(runtime, indent=2)+'\n')
    print(json.dumps(dict(output=report['output'], decision=decision, **runtime),indent=2))


if __name__ == '__main__':
    main()
