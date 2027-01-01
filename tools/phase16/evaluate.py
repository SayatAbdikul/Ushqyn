"""Separate the calibration shortlist from the final, labeled evaluation."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from compiler.phase16.api import compile_model, compiler_id
from compiler.phase16.emit import write_fixture
from compiler.phase16.lower import lower, require
from compiler.phase16.scheduler import search
from compiler.phase16.emit import emit
from compiler.phase16.verify import verify
from compiler.phase16.reference import reference, probabilities, logits_batch, residual_pair
from compiler.phase16.trace import check_trace
from .compile import tune
from .models import load_examples
from .regression import WORK, path_for, stress
from .simulate import run


def without_staging(name, folder):
    """Hold row cuts and SRAM addresses fixed. Load each page on demand."""
    from dataclasses import replace
    from .regression import inputs
    g, b, _ = compile_model(path_for(name), runs=2)
    plan = replace(b.plan, loads=tuple(t.weights for t in b.plan.tiles))
    variant = verify(emit(b.graph, plan))
    paths = [write_fixture(folder/str(i), g, variant, 'cold', x)
             for i,x in enumerate(inputs(name)[:2])]
    rows = run(paths)
    return dict(hashes=variant.digest(), cuts=plan.cuts, input_count=len(paths),
                predicted=plan.estimate(b.graph, 'cold'), elapsed=[r['elapsed_cycles'] for r in rows])


def accuracy(g, xs, ys):
    logits = np.vstack([logits_batch(g,xs[i:i+16]) for i in range(0,len(xs),16)])
    prob = np.stack([np.frombuffer(probabilities(g,y),np.int8) for y in logits])
    return dict(count=len(xs), logits_correct=int((logits.argmax(1)==ys).sum()),
                probability_correct=int((prob.argmax(1)==ys).sum()), logits_sha256=sha256(logits.tobytes()).hexdigest(),
                probabilities_sha256=sha256(prob.tobytes()).hexdigest())


def trace_session(g,b,raws,folder):
    values = [reference(g,x) for x in raws]
    fixtures = [write_fixture(folder/str(i),g,b,'warm' if i else 'prime',x,v)
                for i,(x,v) in enumerate(zip(raws,values,strict=True))]
    data = []
    for x,v,r in zip(raws,values,run(fixtures,session=True,trace=True),strict=True):
        t = check_trace(g,b.plan.tiles,v,r.pop('tiles'))
        scores = bytes.fromhex(r['scores_hex'])
        probs = probabilities(g,scores)
        require(not b.graph.hardware or probs.hex() == r['probabilities_hex'], 'hardware Softmax mismatch')
        data.append(dict(input_sha256=sha256(x).hexdigest(), elapsed=r['elapsed_cycles'],
                         score=r['score_cycles'], scores=scores.hex(), probabilities=probs.hex(),
                         drain=r['final_write_hold_cycles'], trace=t))
    return data


def pilot(name,folder):
    g,b,_ = compile_model(path_for(name),runs='stream')
    xs,ys,ids = load_examples(name,limit=32)
    raws = [x.tobytes() for x in xs]
    rows = trace_session(g,b,raws+[stress(b.graph)],folder)
    full,y,_ = load_examples(name)
    return dict(name=name, compiler=compiler_id(), model=g.provenance['source_sha256'], hashes=b.digest(),
                hardware_softmax=b.graph.hardware, software=accuracy(g,full,y), protocol='prime + 31 warm + stress',
                real_inputs=32, mean_cycles=mean(r['elapsed'] for r in rows[:-1]),
                mean_score_cycles=mean(r['score'] for r in rows[:-1]), records=rows)


def calibrate(name,folder):
    g,b,_ = compile_model(path_for(name),runs='stream')
    xs,_,_ = load_examples(name,'calibration',limit=2)
    winner,report = tune(g,b,'stream',xs,folder,budget=3)
    report['default'] = b.digest()
    report['winner'] = winner.digest()
    elapsed = report.pop('wall_seconds')
    (folder/'time.json').write_text(json.dumps(dict(seconds=elapsed)))
    return report


def residual(folder):
    g = residual_pair()
    tg = lower(g)
    b = verify(emit(tg,search(tg)[0]))
    tests = [bytes([v])*24 for v in (0,127,128)]+[stress(tg)]
    rows = trace_session(g,b,tests,folder)
    for x,r in zip(tests,rows,strict=True):
        a = np.frombuffer(x,np.int8).astype(int)
        y = np.clip(a[:12]+a[12:]+9,-128,127).astype(np.int8)
        require(y.tobytes().hex() == r['scores'], 'residual saturation mismatch')
    return dict(scope='two adjacent equally quantized pooled vectors, no graph branches', rows=rows)


if __name__ == '__main__':
    import sys
    for name in sys.argv[2:]:
        mode = sys.argv[1]
        folder = WORK/mode/name
        result = residual(folder) if mode == 'residual' else (
            pilot(name,folder) if mode == 'pilot' else calibrate(name,folder))
        (WORK/'results'/f'{name}-{mode}.json').write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
        print(name,mode,'verified',flush=True)
