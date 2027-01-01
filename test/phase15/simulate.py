"""Compare Phase 15 programs with the released Phase 14 design, without a board."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'test/phase15'), str(ROOT/'test/phase7')]
from tools.phase7.release import check, read, sha
from tools.phase7.softmax import COMMAND
from tools.phase14.compare import HZ
import observer
import run_memory

RELEASE = ROOT/'hardware/releases/phase14'


def evidence(job):
    path = f'validation/{job}.json'
    check(sha(RELEASE/path) == read(RELEASE/'manifest.json')['artifacts'][path],
          'changed Phase 14 report ' + job)
    return read(RELEASE/path)


def executable(job, pinned, build, out, report):
    # Reuse a local memory simulator only if its binary AND all its source
    # files match the corresponding release. A clean checkout rebuilds it.
    layers = job == 'layers'
    cached = ROOT/'work/phase14/mirror72'/job/'build/Vphase7_memory'
    if (not layers and cached.is_file() and os.access(cached, os.X_OK)
            and sha(cached) == pinned['executable_sha256']):
        report['verilator'] = pinned['verilator']
        return cached

    report['verilator'] = subprocess.check_output(['verilator', '--version'], text=True).strip()
    # Use precisely the .sv source set from the matching Phase 14 test.
    # Verilator must read the target package before its consumers.
    sources = [ROOT/f for f in pinned['sources'] if f.endswith('.sv')]
    sources.sort(key=lambda path: path.name != 'target_pkg.sv')
    if layers:
        top = 'phase7_uart_burst_bridge'
        sources.append(observer.instrument(build))
        flags = ['--public-flat-rw']
    else:
        top = 'phase7_memory'
        run_memory.client_headers(build)
        sources.append(ROOT/'test/phase9/memory.cpp')
        flags = [f'-GCLOCK_HZ={HZ}']
        if job == 'slow':
            flags.append('-DDELAYED_ACK')
    with (out/'build.log').open('w') as log:
        subprocess.run(['verilator', '--cc', '--exe', '--build', '--assert', '-j', '3',
                        '--top-module', top, '--Mdir', build, '-Wno-fatal', *flags, *sources],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return build/('V'+top)


def plans(reference, base, names, layers):
    """One fresh DUT per list. A priming run and its warm runs share one DUT."""
    selected = [n for n in names if not layers or n.startswith('original-')]
    yield [('control', reference/n) for n in selected]
    yield [('cold', base/'cold'/n) for n in selected]
    for model in ('kws', 'vww'):
        inputs = [n for n in names if n.startswith(f'original-{model}-')]
        pinned = f'original-{model}-pinned'
        if not layers:
            yield [('repeat_control_prime', reference/pinned)] + [
                ('repeat_control', reference/n) for n in inputs]
        yield [('prime', base/'prime'/pinned)] + [('warm', base/'warm'/n) for n in inputs]


def metadata(plan, baseline):
    rows = []
    for mode, path in plan:
        old = baseline[path.name]
        hashes = {k: sha(path/k) for k in old['fixture_files']}
        if mode in ('control', 'repeat_control', 'repeat_control_prime') or path.name.startswith('local-'):
            check(hashes == old['fixture_files'], 'changed control '+path.name)
        for file in ('input.bin', 'output.bin', 'probabilities.bin'):
            check(hashes[file] == old['fixture_files'][file], 'changed reference '+str(path/file))
        raw = (path/'commands.bin').read_bytes()
        check(96 <= len(raw) <= 4096 and len(raw) % 16 == 0, 'invalid command size')
        commands = list(COMMAND.iter_unpack(raw))
        stores = [(a, size) for op, a, _, size in commands if op == 1]
        classes = (path/'output.bin').stat().st_size
        check(len(stores) >= 2 and [n for _, n in stores[-2:]] == [classes]*2
              and (path/'checks.txt').read_text().splitlines() == [
                  f'{stores[-2][0]} output.bin', f'{stores[-1][0]} probabilities.bin'],
              'invalid output checks '+str(path))
        if mode == 'warm':
            check(hashes['payload.bin'] == rows[0]['fixture_files']['payload.bin'],
                  'changed model after priming')
            if len(rows) > 1:
                check(hashes['commands.bin'] == rows[1]['fixture_files']['commands.bin'],
                      'input-dependent program')
        rows.append(dict(mode=mode, fixture=path.name, fixture_files=hashes,
                         scores_hex=old['scores_hex'], probabilities_hex=old['probabilities_hex']))
    return rows


def run(exe, prefix, plan, baseline, layers):
    before = metadata(plan, baseline)
    args = [str(observer.SEED), '41'] if layers else []
    subprocess.run([exe, *args, prefix, *(path for _, path in plan)], check=True)
    check(before == metadata(plan, baseline), 'program changed during simulation')
    if layers:
        return observer.read_tiles(prefix, plan, before)
    counters = map(json.loads, prefix.read_text().splitlines())
    for row, values in zip(before, counters, strict=True):
        check(values['tensor_checks'] == 2 and 0 < values['score_cycles'] < values['elapsed_cycles']
              and values['final_write_hold_cycles'] > 0, 'missing score, Softmax or write drain')
        if row['mode'] == 'control':
            check(all(baseline[row['fixture']][k] == v for k, v in values.items()),
                  'Phase 14 replay mismatch '+row['fixture'])
        row.update(values, status='passed')
    return before


def simulate(job, reference, base, out):
    """Time independent and repeated runs, or check intermediate tensors."""
    check(job in ('memory', 'slow', 'layers'), 'unknown Phase 15 job')
    reference, base, out = (Path(p).resolve() for p in (reference, base, out))
    out.mkdir(parents=True, exist_ok=True)
    layers = job == 'layers'
    pinned = evidence(job)
    timing = evidence('memory') if layers else pinned
    check(timing['clock_hz'] == HZ and timing['delayed_ack'] == (job == 'slow')
          and not timing['single_line'], 'wrong Phase 14 memory configuration')
    baseline = {r['fixture']: r for r in timing['results']}
    batches = list(plans(reference, base, baseline, layers))
    sources = dict(pinned['sources'])
    for f in ('test/phase15/simulate.py', 'test/phase15/observer.py'):
        sources[f] = sha(ROOT/f)
    report = dict(status='running', physical_board=False, clock_hz=HZ, sources=sources,
                  engine='fast', results=[])
    if layers:
        report['stall_seed'] = observer.SEED
    else:
        report.update(delayed_ack=job == 'slow', single_line=False, refresh_period_cycles=HZ//64000)
    path = out/'report.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    try:
        check(all(sha(ROOT/f) == h for f, h in sources.items()), 'Phase 14 source mismatch')
        with TemporaryDirectory(dir=out) as tmp:
            exe = executable(job, pinned, Path(tmp), out, report)
            report['executable_sha256'] = sha(exe)
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(run, exe, Path(tmp)/str(i), plan, baseline, layers)
                           for i, plan in enumerate(batches)]
                rows = [r for future in futures for r in future.result()]
            check(sha(exe) == report['executable_sha256'], 'changed simulator')
        report['results'] = observer.compare(rows, pinned) if layers else rows
        check(all(sha(ROOT/f) == h for f, h in sources.items()), 'changed simulation source')
        report['status'] = 'passed'
    except BaseException:
        report['status'] = 'failed'
        raise
    finally:
        path.write_text(json.dumps(report, indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', choices=('memory', 'slow', 'layers'))
    parser.add_argument('reference', type=Path, help='Phase 14 programs directory')
    parser.add_argument('base', type=Path, help='Phase 15 cold, prime and warm directories')
    parser.add_argument('out', type=Path)
    simulate(**vars(parser.parse_args()))
