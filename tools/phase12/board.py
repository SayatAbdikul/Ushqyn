"""Check extracted Phase 12 files offline. Only --run opens a serial device."""
import argparse
import json
from statistics import mean
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import (
    BurstTiledClient, load, load_fixtures,
)
from tools.phase7.release import check, read, sha
from tools.phase9.board import execute as launch
from tools.phase10.board import preflight
from tools.phase12.compare import GOALS, HZ, FALLBACK_HZ
from tools.phase12.release import WORK, RELEASE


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
    parser.add_argument('--base', type=Path)
    parser.add_argument('--fallback', action='store_true',
                        help='Use the 67.5 MHz bitstream and timer')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--port')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1 or (args.run and not (args.port and args.output)):
        parser.error('use positive repeats and supply --port and --output with --run')
    hz = FALLBACK_HZ if args.fallback else HZ
    folder = RELEASE/'fallback' if args.fallback else RELEASE
    if args.base is None:
        args.base = (WORK/'fallback' if args.fallback else WORK)/'release'
    release = read(folder/'manifest.json')
    fixtures = load_fixtures(args.base/'programs', fast=True)
    check(release['timer_hz'] == hz and release['baud'] == 750000 and
          release['inventory_sha256'] == sha(args.base/'programs/manifest.json') and
          release['bitstream_sha256'] == sha(args.base/'ushqyn.fs'), 'wrong package')
    if not args.run:
        print(f"Verified Phase 12 image and programs at {hz/1e6:g} MHz offline")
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
