"""Check the datapath, rolling buffer and board client against Phase 14 RTL."""
import json
from pathlib import Path
import subprocess
import sys

from simulate import design, ROOT
from tools.phase7.board import BurstTiledClient, load, load_fixtures
from tools.phase7.release import check, sha
from tools.phase14.compare import HZ
from tools.phase14.board import execute, preflight


class Loopback:
    def __init__(self, process):
        self.process = process

    def write(self, packet):
        self.process.stdin.write(len(packet).to_bytes(2, 'little') + packet)
        self.process.stdin.flush()
        return len(packet)

    def read(self, count):
        return self.process.stdout.read(count)


def run(base, out, hz=HZ):
    rtl = [f for f in design() if Path(f).name not in ('uart_rx.sv', 'uart_tx.sv')]
    top = 'phase7_memory'
    units = [f for f in rtl if Path(f).stem in {
        'mult9', 'array', 'short_rows', 'mirror', 'stream_engine', 'compact_issue', 'post', 'hs_sdram_burst_port', 'sdram_refresh'}]
    tests = ['test/phase14/units.sv', 'test/phase10/controller.sv', 'test/phase14/memory.sv',
             'test/phase10/serial.cpp']
    files = rtl + tests + ['test/phase14/diagnostics.py', 'test/phase14/simulate.py',
                           'tools/phase14/board.py', 'tools/phase10/board.py', 'tools/phase9/board.py', 'tools/phase7/board.py',
                           'tools/phase6/uart_burst.py', 'tools/phase4/tiled_host.py', 'tools/phase2/host.py']
    hashes = {f: sha(ROOT/f) for f in files}
    out.mkdir(parents=True, exist_ok=True)
    for name, flags, sources in [
        ('units', ['--binary', '--timing'], units+tests[:2]),
        ('loopback', ['--cc', '--exe', '--build'], rtl+tests[1:]),
    ]:
        build = out.resolve()/name
        with (out/(name+'.log')).open('w') as log:
            subprocess.run(['verilator', *flags, '-j', '3', '--assert', '--top-module', top, f'-GCLOCK_HZ={hz}',
                            '--Mdir', build, *(ROOT/f for f in sources)], check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        exe = build/('V'+top)
        if name == 'units':
            subprocess.run([exe], check=True)
    fixtures = load_fixtures(base, fast=True)
    with subprocess.Popen([exe], stdout=subprocess.PIPE, stdin=subprocess.PIPE) as proc:
        client = BurstTiledClient(Loopback(proc))
        probe = preflight(client)
        trials = []
        for f in fixtures:
            if f.row['name'] in ('original-kws-pinned', 'original-vww-pinned'):
                load(client, f)
                trials.append(dict(name=f.row['name'], **execute(client, f, hz)))
        proc.stdin.close()
        check(proc.wait(timeout=10) == 0, 'loopback failed')
    check(all(sha(ROOT/f) == h for f, h in hashes.items()), 'diagnostic sources changed')
    report = dict(physical_board=False, clock_hz=hz, status='passed', sources=hashes,
                  results=trials, long_read=probe, dense_lengths=[*range(1,21),27,63,64,65,66,255,256])
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Board client loopback passed', probe)


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv)>3 else HZ)
