"""Check extracted Phase 10 files offline. Only --run opens a serial device."""
import argparse
import json
from statistics import mean
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import (
    BurstTiledClient, PROGRAM, SEQ, checkpoint, load, load_fixtures, memory_test,
)
from tools.phase7.release import check, read, sha
from tools.phase9.board import execute
from tools.phase10.compare import GOALS, HZ
from tools.phase10.release import WORK


def preflight(client):
    """Run memory checks before any timed launches, using scratch space only."""
    client.capabilities()
    client.wait_idle(30)
    check(client.read(SEQ+4, 4) == b'SEQ4', 'missing sequencer')
    checkpoint(client)
    try:
        client.read(PROGRAM+16384, 1)
    except RuntimeError as exc:
        if str(exc) != 'device command status 4':
            raise
    else:
        raise ValueError('expected 16 KiB command RAM')
    memory_test(client)
    # Eight bytes before the boundary, two full rows and a five-byte tail.
    # Vary the upper address bits so a repeated 256-byte chunk cannot pass.
    base, n = 0x6003f8, 2061
    pattern = bytes((i*47 + (i >> 8)*19) & 255 for i in range(n))
    client.write_external(base, pattern)
    check(client.read_external(base, n) == pattern, 'long-read pattern upload')
    client.write(0, bytes(v ^ 255 for v in pattern) + b'END')
    status = client.transfer(dict(direction='to_sram', ext=base, sram=0, bytes=n))
    check(client.read(0, n+3) == pattern + b'END', 'long-read data or tail mask')
    return dict(checked_bytes=n, dma_cycles=status['dma_elapsed_cycles'])


def screen(client, fixtures, repeats, stream):
    timed = {}
    for fixture in fixtures:
        load(client, fixture)
        name = fixture.row['name']
        trials = ['stress'] if name.endswith('-stress') else ['warmup'] + ['timed']*repeats
        for trial, kind in enumerate(trials):
            record = dict(name=name, kind=kind, trial=trial)
            try:
                record.update(execute(client, fixture))
            except Exception as exc:
                stream.write(json.dumps(dict(record, failure=str(exc)))+'\n')
                raise
            stream.write(json.dumps(record)+'\n')
            stream.flush()
            if kind == 'timed' and name.startswith('original-'):
                timed.setdefault(fixture.row['model'], []).append(record)
    result = {}
    for model, count in [('kws', 5), ('vww', 3)]:
        runs = timed[model]
        check(len(runs) == repeats*count, 'incomplete board results')
        total = mean(r['total_ms'] for r in runs)
        result[model] = dict(timed_runs=len(runs), mean_total_ms=total,
                             mean_score_ms=mean(r['score_ms'] for r in runs),
                             within_goal=total <= GOALS[model])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=WORK/'release')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--port')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1 or (args.run and not (args.port and args.output)):
        parser.error('use positive repeats and supply --port and --output with --run')
    release = read(ROOT/'hardware/releases/phase10/manifest.json')
    fixtures = load_fixtures(args.base/'programs', fast=True)
    check(release['timer_hz'] == HZ and release['baud'] == 750000 and
          release['inventory_sha256'] == sha(args.base/'programs/manifest.json') and
          release['bitstream_sha256'] == sha(args.base/'ushqyn.fs'), 'wrong package')
    if not args.run:
        print('Verified Phase 10 image and programs offline')
        return
    import serial
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'summary.json'
    raw = args.output/'executions.jsonl'
    summary = dict(physical_board=True, timer_hz=HZ, port=args.port, status='running',
                   supplied_bitstream_sha256=release['bitstream_sha256'],
                   inventory_sha256=release['inventory_sha256'], repeats=args.repeats)
    path.write_text(json.dumps(summary, indent=2)+'\n')
    try:
        with raw.open('x') as stream, serial.Serial(args.port, 750000, timeout=5, write_timeout=5) as uart:
            client = BurstTiledClient(uart)
            summary['long_read'] = preflight(client)
            summary['original_means'] = screen(client, fixtures, args.repeats, stream)
        summary.update(status='passed', executions_sha256=sha(raw))
    except BaseException:
        summary.update(status='failed')
        raise
    finally:
        path.write_text(json.dumps(summary, indent=2)+'\n')
    print(path)


if __name__ == '__main__':
    main()
