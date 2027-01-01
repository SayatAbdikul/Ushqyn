"""Run the Phase 13 synthesis sources against the existing byte-level UART clients."""
from pathlib import Path
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'test/phase7')]
from tools.phase7.simulate_bridge import fixture_info
from tools.phase13.compare import RECIPE
from tools.phase7.release import check, read, sha
import run_memory
import run_recovery


def design():
    return ['test/phase13/mult9.sv'] + re.findall(r'^    (rtl/\S+\.sv)$', RECIPE.read_text(), re.M)


def bridge_sources():
    extra = {'sdram_refresh.sv', 'hs_sdram_burst_port.sv', 'uart_rx.sv', 'uart_tx.sv'}
    return [f for f in design() if Path(f).name not in extra]


def simulate(job, base, out, hz):
    bridge = bridge_sources() + [run_memory.CLIENT]
    if job == 'recovery':
        run_recovery.FAST_SOURCES = bridge
        run_recovery.simulate(base/'original-kws-pinned', out)
        return
    fixtures = [base/r['name'] for r in read(base/'manifest.json')]
    metadata = [fixture_info(f, fast=True) for f in fixtures]
    build = out.resolve()/'build'
    build.mkdir(parents=True, exist_ok=True)
    if job == 'bridge':
        sources = bridge_sources() + ['test/phase9/prefetch.cpp']
        top, flags = 'phase7_uart_burst_bridge', ['--public-flat-rw']
        runs = [(seed, [str(seed), '41']) for seed in (0, 6063)]
    else:
        check(job in ('memory', 'control', 'slow'), 'unknown job')
        run_memory.client_headers(build)
        sources = [f for f in design() if Path(f).name not in ('uart_rx.sv', 'uart_tx.sv')]
        sources += ['test/phase10/controller.sv', 'test/phase10/memory.sv',
                    'test/phase9/memory.cpp']
        top, flags, runs = 'phase7_memory', [f'-GCLOCK_HZ={hz}'], [(None, [])]
        if job == 'control':
            flags.append("-GSINGLE_LINE=1'b1")
        if job == 'slow':
            flags.append('-DDELAYED_ACK')
    deps = set(sources + [run_memory.CLIENT, 'test/phase7/run_memory.py', 'test/phase13/simulate.py'])
    hashes = {f: sha(ROOT/f) for f in sorted(deps)}
    report = dict(physical_board=False, status='running', engine='fast', sources=hashes,
                  results=[], verilator=subprocess.check_output(['verilator','--version'], text=True).strip())
    if job == 'bridge':
        report.update(aborted_prefetch_beats=[1, 37])
    else:
        report.update(delayed_ack=job == 'slow', single_line=job == 'control',
                      clock_hz=hz, refresh_period_cycles=hz//64000)
    path = out/'report.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    with (out/'build.log').open('w') as log:
        subprocess.run(['verilator','--cc','--exe','--build','--assert','-j','3',
                        '--top-module',top,'--Mdir',build,'-Wno-fatal',*flags,
                        *(ROOT/f for f in sources)], stdout=log, stderr=subprocess.STDOUT, check=True)
    exe = build/('V'+top)
    report['executable_sha256'] = sha(exe)
    for seed, args in runs:
        output = out/('cycles.jsonl' if seed is None else f'seed-{seed}.jsonl')
        subprocess.run([exe, *args, output, *fixtures], check=True)
        rows = map(json.loads, output.read_text().splitlines())
        for info, row in zip(metadata, rows, strict=True):
            check(0 < row['overlap_cycles'] <= min(row['engine_cycles'], row['dma_cycles']),
                  'missing or invalid overlap')
            if seed is not None:
                row.update(stall_seed=seed)
            report['results'].append(dict(**info, **row, status='passed'))
    check(all(sha(ROOT/f) == h for f, h in hashes.items()), 'sources changed during simulation')
    check(metadata == [fixture_info(f, fast=True) for f in fixtures], 'fixtures changed')
    report['status'] = 'passed'
    path.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    simulate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
