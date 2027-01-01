"""Check extracted Phase 9 files offline. Only --run opens a serial device."""
import argparse
import json
from pathlib import Path
from statistics import mean
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import (
    BurstTiledClient, PROGRAM, SEQ, checkpoint, load, load_fixtures, memory_test,
)
from tools.phase7.release import check, read, sha
from tools.phase9.compare import GOALS, HZ
from tools.phase9.programs import WORK


def execute(client, fixture):
    row, files = fixture.row, fixture.files
    client.write_external(0, files['input.bin'])
    check(client.read_external(0, row['input_bytes']) == files['input.bin'], 'input readback')
    # Require a fresh result even on repeated launches of the same program.
    poison = bytes(x ^ 255 for x in files['probabilities.bin'])
    client.write_external(row['probability_ext'], poison)
    check(client.read_external(row['probability_ext'], len(poison)) == poison, 'buffer setup')
    client.write(SEQ, b'\x01')
    status = client.wait_idle(30)
    check(not any(status[k] for k in ('busy', 'error', 'protocol_errors')), f'bad status {status}')
    regs = client.read(SEQ, 32)
    check(regs[:8] == bytes(4)+b'SEQ4', 'bad sequence status')
    total, engine, dma, overlap, index, entry = struct.unpack('<6I', regs[8:])
    score = checkpoint(client)
    check(entry == 0 and index+1 == row['command_count'] and 0 < score < total < 2**31
          and 0 < overlap <= min(engine, dma) and engine+dma-overlap <= total, 'bad timing counters')
    scores = client.read_external(row['output_ext'], row['classes'])
    probs = client.read_external(row['probability_ext'], row['classes'])
    check(scores == files['output.bin'] and probs == files['probabilities.bin'], 'output mismatch')
    return dict(elapsed_cycles=total, score_cycles=score, engine_cycles=engine,
                dma_cycles=dma, overlap_cycles=overlap, score_ms=score*1000/HZ,
                total_ms=total*1000/HZ, scores_hex=scores.hex(), probabilities_hex=probs.hex())


def screen(client, fixtures, repeats, stream):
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
    release = read(ROOT/'hardware/releases/phase9/manifest.json')
    fixtures = load_fixtures(args.base/'programs', fast=True)
    check(release['timer_hz'] == HZ and release['baud'] == 750000 and
          release['inventory_sha256'] == sha(args.base/'programs/manifest.json') and
          release['bitstream_sha256'] == sha(args.base/'ushqyn.fs'), 'wrong package')
    if not args.run:
        print('Verified Phase 9 image and programs offline')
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
            summary['original_means'] = screen(BurstTiledClient(uart), fixtures, args.repeats, stream)
        summary.update(status='passed', executions_sha256=sha(raw))
    except BaseException:
        summary.update(status='failed')
        raise
    finally:
        path.write_text(json.dumps(summary, indent=2)+'\n')
    print(path)


if __name__ == '__main__':
    main()
