"""Run immutable Phase 14 RTL with either historical uploads or a retained session."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.softmax import COMMAND, SDRAM

HZ = 72_000_000
WORK = ROOT/'work/phase16/sim'
RELEASE = ROOT/'hardware/releases/phase14'
HARNESS = ROOT/'test/phase16/memory.cpp'


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _headers(folder):
    # client_headers uses the pinned byte-level helper from bridge.cpp.
    from runpy import run_path
    run_path(str(ROOT/'test/phase7/run_memory.py'))['client_headers'](folder)


def executable(delayed=False, work=None):
    """Cache a verified executable per memory profile and source/tool version."""
    import fcntl
    job = 'slow' if delayed else 'memory'
    rel = f'validation/{job}.json'
    evidence = (RELEASE/rel).read_bytes()
    manifest = json.loads((RELEASE/'manifest.json').read_bytes())
    _check(_sha(evidence) == manifest['artifacts'][rel], 'stale Phase 14 evidence')
    pinned = json.loads(evidence)
    _check(pinned['clock_hz'] == HZ and not pinned['single_line']
           and pinned['delayed_ack'] == delayed, 'wrong memory profile')
    sources = [ROOT/f for f in pinned['sources'] if f.endswith('.sv')]
    sources.sort(key=lambda p: p.name != 'target_pkg.sv')
    for path in sources:
        _check(_sha(path.read_bytes()) == pinned['sources'][str(path.relative_to(ROOT))],
               f'changed Phase 14 source {path.name}')
    deps = [ROOT/'test/phase7/run_memory.py', ROOT/'test/phase7/bridge.cpp',
            HARNESS, Path(__file__)]
    key = dict(sources={p.name: _sha(p.read_bytes()) for p in deps}, evidence=_sha(evidence),
               verilator=subprocess.check_output(['verilator', '--version'], text=True).strip())
    home = Path(work or WORK).resolve()/job
    home.mkdir(parents=True, exist_ok=True)
    binary, stamp = home/'Vphase7_memory', home/'cache.json'
    with (home/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if binary.exists() and stamp.exists():
            old = json.loads(stamp.read_bytes())
            if old['key'] == key and _sha(binary.read_bytes()) == old['sha256']:
                return binary
        with TemporaryDirectory(dir=home) as tmp:
            build = Path(tmp)
            _headers(build)
            flags = ['-DDELAYED_ACK'] if delayed else []
            with (home/'build.log').open('w') as log:
                subprocess.run(['verilator', '--cc', '--exe', '--build', '--assert',
                                '-j', '3', '--public-flat-rw', '--top-module', 'phase7_memory',
                                '--Mdir', build, '-Wno-fatal', f'-GCLOCK_HZ={HZ}',
                                *flags, *sources, HARNESS],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            (build/binary.name).replace(binary)
            (build/'cache.json').write_text(json.dumps(dict(key=key, sha256=_sha(binary.read_bytes()))))
            (build/'cache.json').replace(stamp)
        return binary


@dataclass
class Fixture:
    path: Path
    row: dict
    files: dict[str, bytes]

    @property
    def mode(self):
        return self.row.get('mode')

    @property
    def full(self):
        return 'probabilities.bin' in self.files


def fixture(path):
    """Decode outputs from the actual stores. Cross-check any supplied manifest."""
    path = Path(path).resolve()
    meta = path/'manifest.json'
    row = json.loads(meta.read_bytes()) if meta.exists() else {}
    files = {k: (path/k).read_bytes() for k in (
        'commands.bin', 'input.bin', 'payload.bin', 'checks.txt', 'output.bin')}
    if (path/'probabilities.bin').exists():
        files['probabilities.bin'] = (path/'probabilities.bin').read_bytes()
    if 'hashes' in row:
        _check(all(row['hashes'].get(k) == _sha(data) for k, data in files.items()),
               f'{path.name}: fixture file hash mismatch')
    program, payload, data = (files[k+'.bin'] for k in ('commands', 'payload', 'input'))
    _check(0 < len(program) <= 4096 and len(program) % 16 == 0
           and 0 < len(data) <= SDRAM and 0 < len(payload) <= SDRAM, 'invalid program or memory size')
    code = list(COMMAND.iter_unpack(program))
    marks = [i for i, cmd in enumerate(code) if cmd == (4, 0, 0, 0)]
    _check(len(marks) == 1 and marks[0] > 0 and code[-1] == (0, 0, 0, 0)
           and all(op for op, *_ in code[:-1]), 'invalid checkpoint or termination')
    mark = marks[0]
    for op, a, b, n in code:
        if op in (1, 257):
            _check((a | b) % 8 == 0 and n > 0 and a+n <= SDRAM and b+n <= 65536,
                   'unsafe memory transfer')
        elif op == 2:
            _check((a, b, n) == (0, 1 << 31, 0), 'invalid RUN')
        else:
            _check(op in (0, 4, 259, 515, 771, 517, 3077), 'invalid command')
    before = [c for c in code[:mark] if c[0] == 1]
    after = [c for c in code[mark:] if c[0] == 1]
    n = len(files['output.bin'])
    full = 'probabilities.bin' in files
    _check(0 < n <= 256 and before and before[-1][3] == n and len(after) == int(full),
           'invalid score or probability store')
    score, sram = before[-1][1:3]
    probs = after[0][1] if full else None
    checks = [f'{score} output.bin']
    soft = [(i, cmd) for i, cmd in enumerate(code) if cmd[0] & 255 == 5]
    if full:
        checks.append(f'{probs} probabilities.bin')
        _check(n in (2, 12) and len(files['probabilities.bin']) == n and after[0][3] == n
               and abs(probs-score) >= n and len(soft) == 1 and soft[0][0] > mark
               and soft[0][1][:2] == (5 | n << 8, sram) and soft[0][1][3] == after[0][2],
               'invalid hardware Softmax layout')
    else:
        _check(not soft, 'unexpected Softmax in scores-only mode')
    _check(files['checks.txt'].decode().splitlines() == checks, 'output checks differ from program')
    for k, value in dict(output_ext=score, probability_ext=probs, classes=n,
                         command_count=len(code), input_bytes=len(data)).items():
        _check(row.setdefault(k, value) == value, f'{path.name}: {k} mismatch')
    return Fixture(path, row, files)


def validate(paths, session=False):
    fixtures = [fixture(p) for p in paths]
    _check(fixtures, 'empty run list')
    if session:
        first = fixtures[0]
        _check(first.mode in (None, 'prime'), 'session must begin with priming')
        for f in fixtures[1:]:
            _check(f.mode in (None, 'warm') and f.row.get('model') == first.row.get('model')
                   and f.full == first.full and f.row['classes'] == first.row['classes']
                   and f.files['payload.bin'] == first.files['payload.bin']
                   and f.files['commands.bin'] == fixtures[1].files['commands.bin'],
                   'incompatible warm launch')
    return fixtures


def _check_tiles(f, tiles):
    """Match observed launches and 24-byte descriptors to actual commands."""
    launches = []
    for pc, (op, src, dst, size) in enumerate(COMMAND.iter_unpack(f.files['commands.bin'])):
        if op == 257 and dst == 0xc000:
            _check(size == 24, 'invalid descriptor transfer')
            desc = f.files['payload.bin'][src:src+size]
        if op == 2:
            launches.append((pc, desc.hex()))
    _check(launches and launches == [(t['pc'], t['config']) for t in tiles],
           'different launch order or descriptors')


def run(paths, *, delayed=False, session=False, trace=False, work=None):
    """Return one counter record per path, sharing the simulated device in order.

    Historical regression runs upload every fixture. In session mode supply
    the first real input with a priming program and the others with warm code.
    Trace writes use issue order, before any inverse channel permutation.
    """
    fixtures = validate(paths, session)
    exe = executable(delayed, work)
    with TemporaryDirectory(dir=exe.parent) as tmp:
        report = Path(tmp)/'counters.jsonl'
        subprocess.run([exe, report, str(int(session)), str(int(trace)),
                        *(f.path for f in fixtures)], check=True)
        rows = [json.loads(line) for line in report.read_text().splitlines()]
    for i, (f, row) in enumerate(zip(fixtures, rows, strict=True)):
        _check(fixture(f.path) == f, 'fixture changed during simulation')
        _check(row['reset'] == row['payload_upload'] == int(not session or i == 0)
               and row['program_upload'] == int(not session or i < 2), 'unexpected session reloading')
        _check(row['tensor_checks'] == 1 + f.full, 'missing output checks')
        if trace:
            _check_tiles(f, row['tiles'])
        row.update(fixture=f.path.name, mode=f.mode, status='passed', physical_board=False,
                   scores_hex=f.files['output.bin'].hex(),
                   probabilities_hex=f.files.get('probabilities.bin', b'').hex(),
                   score_ms=row['score_cycles']*1000/HZ, total_ms=row['elapsed_cycles']*1000/HZ)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--session', action='store_true')
    parser.add_argument('--delayed', action='store_true')
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = run(args.paths, delayed=args.delayed, session=args.session, trace=args.trace)
    data = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(data+'\n')
    else:
        print(data)


if __name__ == '__main__':
    main()
