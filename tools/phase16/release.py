"""Rebuild and verify the Phase 16 compiler, handoff files and simulation evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from compiler.phase16.api import CLOCK, IMAGE, ROOT, compile_model, compiler_id, export
from compiler.phase16.emit import MODES, write_fixture
from compiler.phase16.lower import require
from compiler.phase16.reference import reference
from .evaluate import calibrate, pilot, residual, without_staging
from .board import run as board_run
from .models import inventory
from .regression import LIMITS, WORK, historical, inputs, path_for
from .study import study

RELEASE = ROOT/'hardware/releases/phase16'
RESULTS = WORK/'results'
FROZEN = RELEASE/'freeze.json'
PACK = WORK/'release'


def blob(value):
    return (json.dumps(value,sort_keys=True,indent=2)+'\n').encode()


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def suite():
    rows = inventory()
    require(len(rows) == 4 and sum(r['split']=='holdout' for r in rows) == 2,'expected two reserved models')
    return [*LIMITS,*(r['name'] for r in rows)]


def sources():
    paths = [p for name in ('compiler','test','tools') for p in (ROOT/name/'phase16').glob('*')
             if p.suffix in ('.py','.cpp')]
    paths += [ROOT/'benchmarks/phase16'/f for f in ('manifest.json','original_inputs.json')]
    paths += [FROZEN,RELEASE/'first_attempt.json', ROOT/'hardware/releases/phase15/manifest.json']
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def build():
    image = gzip.decompress((ROOT/'hardware/releases/phase14/ushqyn.fs.gz').read_bytes())
    require(sha256(image).hexdigest()==IMAGE, 'changed Phase 14 bitstream')
    PACK.mkdir(parents=True,exist_ok=True)
    (PACK/'ushqyn.fs').write_bytes(image)
    records, runtime = {}, {}
    for name in suite():
        start = perf_counter()
        g,b,log = compile_model(path_for(name))
        runtime[name] = perf_counter()-start
        root = PACK/name
        manifest = export(root,g,b,1,log)
        xs = inputs(name)[:4]
        expected = [reference(g,x) for x in xs]
        files = {}
        for mode in MODES:
            paths = []
            for j,x in enumerate(xs):
                path = write_fixture(root/mode/str(j),g,b,mode,x,expected[j])
                paths.append(path)
                files[f'{mode}/{j}'] = digest(path/'manifest.json')
            if mode == 'cold':
                board_run(paths)
        board_run([root/'prime/0',*(root/'warm'/str(i) for i in range(1,len(xs)))],session=True)
        records[name] = dict(model=manifest['model'], hashes=b.digest(), output=manifest['output'],
                             manifest=digest(root/'manifest.json'), fixtures=files, count=len(xs),
                             decisions=[b.plan.decision(b.graph,n) for n in (1,2,6,24,'stream')])
    (WORK/'compile_seconds.json').write_bytes(blob(runtime))
    return records


def run_suite(dest):
    dest.mkdir(parents=True,exist_ok=True)
    def simulate(name):
        g,b,_ = compile_model(path_for(name))
        data = study(g,b.graph,inputs(name)[:2],dest/'study'/name)
        (dest/f'{name}-study.json').write_bytes(blob(data))
        (dest/f'{name}-tune.json').write_bytes(blob(calibrate(name,dest/'tune'/name)))
        (dest/f'{name}-pilot.json').write_bytes(blob(pilot(name,dest/'pilot'/name)))
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(simulate,suite()))
    (dest/'vww-no-stage.json').write_bytes(blob(without_staging('vww',dest/'no-stage')))
    (dest/'join-residual.json').write_bytes(blob(residual(dest/'residual')))
    (dest/'regression.json').write_bytes(blob(historical(dest/'historical')))


def check_results(records, folder):
    regression = read(folder/'regression.json')
    for name,(count,cold,warm) in LIMITS.items():
        for mode,total in (('cold',cold),('warm',warm)):
            rows = (regression['cold'] if mode == 'cold' else regression['warm'][name][1:])
            timed = [r for r in rows if r['fixture'].startswith('original-'+name+'-')
                     and not r['fixture'].endswith('stress')]
            n = sum(r['elapsed_cycles'] for r in timed)
            require(len(timed) == count and 100*n <= 101*total and
                    all(r['status']=='passed' and r['mode']==mode and r['trace']['logical_codes'] > 0
                        and r['score_cycles'] < r['final_write_accept_cycle'] < r['elapsed_cycles']
                        and r['final_write_hold_cycles'] > 0 for r in timed), f'{name} {mode} failed')
            require(n == regression['gates'][name+'-'+mode]['cycles'], 'different gate total')
    frozen = read(FROZEN)
    first = read(RELEASE/'first_attempt.json')
    for name,item in records.items():
        p = read(folder/f'{name}-pilot.json')
        s = read(folder/f'{name}-study.json')
        t = read(folder/f'{name}-tune.json')
        baseline = frozen['development'].get(name) or first[name]['hashes']
        require((name in first and first[name]['status']=='failed') or baseline == item['hashes'],
                f'{name} changed after freeze')
        require(p['hashes']==t['default']==s['stream']['binaries']==item['hashes'] and
                p['model']==item['model'], f'{name} stale program')
        require(len(p['records'])==33 and p['real_inputs']==32 and
                all(r['drain'] > 0 and r['trace']['logical_codes'] > 0 for r in p['records']),
                f'{name} incomplete trace')
        require([r['runs'] for r in s['sessions']]==[1,2,6,24] and s['stream_samples']==23
                and set(s['ablations'])=={'double','prefetch','full'}, 'incomplete study')
        require(t['candidates'][0]['hashes']==item['hashes'] and
                t['tested']==len(t['candidates']) <= frozen['budget'] and
                not set(t['calibration_sha256']).intersection(r['input_sha256'] for r in p['records']),
                'invalid tuning partition')
    require(len(read(folder/'join-residual.json')['rows'])==4,'incomplete residual test')
    no_stage = read(folder/'vww-no-stage.json')
    require(no_stage['cuts']==read(folder/'vww-study.json')['ablations']['full']['cuts']
            and len(no_stage['elapsed'])==2,'incomplete VWW ablation')
    return regression['gates']


def package(records):
    gates = check_results(records,RESULTS)
    out = RELEASE/'validation'
    out.mkdir(exist_ok=True)
    names = [f'{n}-{mode}.json' for n in suite() for mode in ('pilot','study','tune')]
    names += ['regression.json','join-residual.json','litert.json','vww-no-stage.json']
    for filename in names:
        (out/filename).write_bytes(blob(read(RESULTS/filename)))
    info = dict(clock_hz=CLOCK, physical_board=False, image_sha256=IMAGE, compiler=compiler_id(),
                sources=sources(), models=records, gates=gates,
                validation={k:digest(out/k) for k in names})
    (RELEASE/'manifest.json').write_bytes(blob(info))


def verify(records):
    m = read(RELEASE/'manifest.json')
    require(m['sources']==sources() and m['compiler']==compiler_id(), 'compiler or harness changed')
    require(m['image_sha256']==IMAGE and m['clock_hz']==CLOCK and not m['physical_board'], 'invalid target')
    require(m['models']==records,'regenerated program or decision mismatch')
    for f,h in m['validation'].items():
        require(digest(RELEASE/'validation'/f)==h, 'validation hash changed '+f)
    require(m['gates']==check_results(records,RELEASE/'validation'),'inconsistent regression results')
    for name,r in m['gates'].items():
        print(f"{name}  {r['cycles']:,}/{r['maximum']:,} cycles  {r['mean_ms']:.6f} ms  {r['change_pct']:+.3f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('package','check','extract','replay','simulate'))
    action = p.parse_args().action
    if action=='simulate':
        run_suite(WORK/'reproduction')
        check_results(build(),WORK/'reproduction')
        for f in (WORK/'reproduction').glob('*.json'):
            archived = read(RELEASE/'validation'/f.name)
            actual = read(f)
            # First-attempt runs record the compiler before the spatial fix.
            # Require byte-identical executables, inputs, outputs and timing.
            for row in (actual,archived):
                row.pop('compiler',None)
            require(actual==archived, 'different result '+f.name)
        return
    records = build()
    if action=='package':
        package(records)
    verify(records)
    if action=='replay':
        actual = historical(WORK/'replay')
        require(actual == read(RELEASE/'validation/regression.json'), 'different matched simulation')
    print('Verified six compiled models and the unchanged 72 MHz image in',PACK)


if __name__=='__main__':
    main()
