"""Matched Phase 15 regression. These pins never participate in schedule selection."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from compiler.phase16.api import ROOT, compile_model
from compiler.phase16.emit import write_fixture
from compiler.phase16.lower import require
from compiler.phase16.reference import reference
from compiler.phase16.trace import check_trace
from tools.phase16.simulate import run

WORK = ROOT/'work/phase16'
P7 = ROOT/'hardware/releases/phase7'
BASE = ROOT/'work/phase15/release'
LIMITS = dict(kws=(5,150453,145261), vww=(3,198582,198386))


def original(name):
    records = json.loads((ROOT/f'benchmarks/manifests/{name}.json').read_bytes())
    rec, = [r for r in records['files'] if r['path'].endswith(
        '/kws_ref_model.tflite' if name == 'kws' else '/vww_96_int8.tflite')]
    return records['revision'], rec


def prepare():
    from tools.research.fetch_artifacts import fetch
    for name in LIMITS:
        revision, rec = original(name)
        # The existing fetch helper checks all entries plus one required final file.
        fetch(dict(revision=revision, files=[], evaluator_rules=rec), ROOT/'work/upstream')
        print(path_for(name))


def path_for(name):
    if name in LIMITS:
        _, rec = original(name)
        path = ROOT/'work/upstream'/rec['path']
        require(path.is_file(), f'missing {path.name}, run make p16-prepare')
        require(sha256(path.read_bytes()).hexdigest() == rec['sha256'], 'changed original model')
        return path
    from .models import model_path
    return model_path(name)


def inputs(name):
    if name not in LIMITS:
        from .models import load_examples
        return [x.tobytes() for x in load_examples(name,limit=32)[0]]
    pin = json.loads((P7/'manifest.json').read_bytes())['artifacts']['programs.zip']
    require(sha256((P7/'programs.zip').read_bytes()).hexdigest()==pin, 'changed Phase 7 archive')
    result = []
    with ZipFile(P7/'programs.zip') as archive:
        records = json.loads(archive.read('inputs/manifest.json'))['inputs']
        for j in range(LIMITS[name][0]):
            f = f'{name}-{j}.bin'
            data = archive.read('inputs/'+f)
            rec, = [r for r in records if r['file'] == f]
            require(sha256(data).hexdigest() == rec['sha256'], f'changed input {f}')
            result.append(data)
    return result


def stress(target):
    return np.random.default_rng(6062).integers(-128,128,target.input.shape,dtype=np.int8).tobytes()


def originals(folder):
    cases = {}
    for name in LIMITS:
        g,b,_ = compile_model(path_for(name))
        paths = {mode:[] for mode in b.programs}
        for j,x in enumerate([*inputs(name),stress(b.graph)]):
            sample = 'stress' if j == LIMITS[name][0] else j or 'pinned'
            label = f'original-{name}-{sample}'
            v = reference(g,x)
            for mode in paths:
                if mode == 'prime' and j:
                    continue
                d = write_fixture(folder/mode/label,g,b,mode,x,v)
                for f in ('input.bin','output.bin','probabilities.bin'):
                    require((d/f).read_bytes() == (BASE/mode/label/f).read_bytes(), f'{label}: changed {f}')
                paths[mode].append(d)
            cases[label] = g,b,v
        yield name,paths,cases


def historical(folder):
    cold, warm = [], {}
    for name,paths,cases in originals(folder):
        cold.extend(paths['cold'])
        # Keep the intervening Phase 15 local controls to reproduce refresh history.
        cold.extend(BASE/'cold'/f'local-{name}-{s}' for s in ('pinned','stress'))
        warm[name] = paths['prime']+paths['warm']

    def measure(paths):
        data = []
        for path,row in zip(paths,run(paths,trace=True),strict=True):
            tiles = row.pop('tiles')
            if path.name in cases:
                g,b,v = cases[path.name]
                row['trace'] = check_trace(g,b.plan.tiles,v,tiles)
            data.append(row)
        return data

    with ThreadPoolExecutor(max_workers=3) as workers:
        result = list(workers.map(measure,[cold,*warm.values()]))
    report = dict(cold=result[0], warm=dict(zip(warm,result[1:])), gates={})
    for name,(count,cold_total,warm_total) in LIMITS.items():
        for mode,total,rows in [('cold',cold_total,result[0]),('warm',warm_total,report['warm'][name][1:])]:
            timed = [r for r in rows if r['fixture'].startswith(f'original-{name}-')
                     and not r['fixture'].endswith('stress')]
            require(len(timed) == count, 'missing regression input')
            cycles = sum(r['elapsed_cycles'] for r in timed)
            item = dict(inputs=count, reference=total, maximum=101*total//100, cycles=cycles,
                        mean_ms=cycles/count/72000, score_ms=sum(r['score_cycles'] for r in timed)/count/72000,
                        change_pct=100*(cycles/total-1), passed=100*cycles <= 101*total)
            report['gates'][f'{name}-{mode}'] = item
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:
        prepare()
        raise SystemExit
    report = historical(WORK/'historical')
    (WORK/'results').mkdir(exist_ok=True)
    (WORK/'results/regression.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(report['gates'])
