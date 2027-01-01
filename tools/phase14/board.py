"""Check extracted Phase 14 files offline. Only --run opens a serial device."""
import argparse
import json
from statistics import mean
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import (
    BurstTiledClient, PROGRAM, load, load_fixtures,
)
from tools.phase7.release import check, read, sha
from tools.phase9.board import execute as launch
from tools.phase10.board import preflight as memory_checks
from tools.phase14.compare import GOALS, HZ, PREVIOUS
from tools.phase14.release import WORK, RELEASE


def preflight(client):
    """Reject earlier sequencers before writing any Phase 14 commands."""
    client.wait_idle(30)
    check(len(client.read(PROGRAM+4095, 1)) == 1, 'missing command RAM')
    try:
        client.read(PROGRAM+4096, 1)
    except RuntimeError as exc:
        if str(exc) != 'device command status 4':
            raise
    else:
        raise ValueError('expected Phase 14 with 4 KiB command RAM')
    return dict(memory_checks(client), command_bytes=4096)


def execute(client, fixture, hz=HZ):
    result = launch(client, fixture)
    result.update(score_ms=result['score_cycles']*1000/hz,
                  total_ms=result['elapsed_cycles']*1000/hz)
    return result


def screen(client, fixtures, repeats, stream, hz=HZ):
    timed = {}
    for fixture in fixtures:
        load(client, fixture)
        name = fixture.row['name']
        trials = ['stress'] if name.endswith('-stress') else ['warmup'] + ['timed']*repeats
        for trial, kind in enumerate(trials):
            record = dict(name=name, kind=kind, trial=trial)
            try:
                record.update(execute(client, fixture, hz))
            except Exception as exc:
                stream.write(json.dumps(dict(record, failure=str(exc)))+'\n')
                raise
            stream.write(json.dumps(record)+'\n')
            stream.flush()
            if kind == 'timed' and name.startswith('original-'):
                timed.setdefault(fixture.row['model'], []).append(record)
    result = {}
    previous = read(PREVIOUS/'comparison.json')['models']
    for model, count in [('kws', 5), ('vww', 3)]:
        runs = timed[model]
        check(len(runs) == repeats*count, 'incomplete board results')
        total = mean(r['total_ms'] for r in runs)
        limit = previous[model]['phase13']['total_ms'] * 0.70
        result[model] = dict(timed_runs=len(runs), mean_total_ms=total,
                             mean_score_ms=mean(r['score_ms'] for r in runs),
                             within_stretch_vs_phase13_simulation=total <= limit,
                             within_goal=total <= GOALS[model])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--port')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1 or (args.run and not (args.port and args.output)):
        parser.error('use positive repeats and supply --port and --output with --run')
    hz = HZ
    if args.base is None:
        args.base = WORK/'release'
    release = read(RELEASE/'manifest.json')
    fixtures = load_fixtures(args.base/'programs', fast=True)
    check(all(f.row['command_bytes'] <= 4096 for f in fixtures), 'command RAM overflow')
    check(release['timer_hz'] == hz and release['baud'] == 750000 and
          release['inventory_sha256'] == sha(args.base/'programs/manifest.json') and
          release['bitstream_sha256'] == sha(args.base/'ushqyn.fs'), 'wrong package')
    if not args.run:
        print(f"Verified Phase 14 image and programs at {hz/1e6:g} MHz offline")
        return
    import serial
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'summary.json'
    raw = args.output/'executions.jsonl'
    summary = dict(physical_board=True, timer_hz=hz, port=args.port, status='running',
                   supplied_bitstream_sha256=release['bitstream_sha256'],
                   inventory_sha256=release['inventory_sha256'], repeats=args.repeats)
    path.write_text(json.dumps(summary, indent=2)+'\n')
    try:
        with raw.open('x') as stream, serial.Serial(args.port, 750000, timeout=5, write_timeout=5) as uart:
            client = BurstTiledClient(uart)
            summary['long_read'] = preflight(client)
            summary['original_means'] = screen(client, fixtures, args.repeats, stream, hz)
        summary.update(status='passed', executions_sha256=sha(raw))
    except BaseException:
        summary.update(status='failed')
        raise
    finally:
        path.write_text(json.dumps(summary, indent=2)+'\n')
    print(path)


if __name__ == '__main__':
    main()
