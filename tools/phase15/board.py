"""Check the Phase 15 package offline. Only --run opens a serial port."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import BurstTiledClient, PROGRAM, load
from tools.phase7.bundle import save
from tools.phase7.release import check, sha
from tools.phase14.board import execute, preflight
from tools.phase15.compare import HZ, INPUTS, summarize, targets
from tools.phase15.programs import load_programs
from tools.phase15.release import RELEASE, WORK, check_manifest, inventories


def offline(base):
    manifest = check_manifest(RELEASE)
    check(inventories(base) == manifest['inventories'] and
          sha(base/'ushqyn.fs') == manifest['bitstream_sha256'], 'wrong board package')
    return load_programs(base)


class RetainedModel:
    """Keep the table, fixed input padding and parameter banks live between launches.

    A new session always primes. After a failed transaction the caller
    must start a new session. Never reuse state across an external reset.
    """
    def __init__(self, client):
        self.client = client
        self.active = None

    def prime(self, fixture, warm):
        self.active = None
        check(fixture.row['mode'] == 'prime' and warm.row['mode'] == 'warm'
              and fixture.row['name'] == warm.row['name']
              and fixture.files['payload.bin'] == warm.files['payload.bin'], 'incompatible prime')
        load(self.client, fixture)
        result = execute(self.client, fixture)
        # Do not reset the device or reload its model between these steps.
        code = warm.files['commands.bin']
        self.client.write(PROGRAM, code)
        check(self.client.read(PROGRAM, len(code)) == code, 'warm program readback')
        self.active = self.key(warm)
        return result

    @staticmethod
    def key(fixture):
        row = fixture.row
        return (row['model'], row['hashes']['payload.bin'], row['hashes']['commands.bin'])

    def infer(self, fixture):
        key = self.active
        self.active = None
        check(key is not None and fixture.row['mode'] == 'warm' and self.key(fixture) == key,
              'model requires priming')
        result = execute(self.client, fixture)
        self.active = key
        return result


def screen(client, programs, repeats, stream):
    """Measure independent jobs separately from a same-model input sequence."""
    def trial(mode, name, i, fn, *args):
        row = dict(mode=mode, fixture=name, trial=i)
        try:
            row.update(fn(*args))
        except Exception as exc:
            row['failure'] = str(exc)
            raise
        finally:
            stream.write(json.dumps(row)+'\n')
            stream.flush()
        return row

    def cold(fixture):
        load(client, fixture)
        return execute(client, fixture)

    results = {}
    for model, names in INPUTS.items():
        cases = [*names, f'original-{model}-stress']
        records = [trial('cold', n, 0, cold, programs['cold'][n]) for n in cases]
        session = RetainedModel(client)
        pinned = names[0]
        prime = trial('prime', pinned, 0, session.prime,
                      programs['prime'][pinned], programs['warm'][pinned])
        warm = [trial('warm', n, i, session.infer, programs['warm'][n])
                for i in range(repeats) for n in names]
        trial('warm', cases[-1], 0, session.infer, programs['warm'][cases[-1]])
        data = dict(cold=summarize(records[:-1]), prime=summarize([prime]), warm=summarize(warm))
        for mode in ('cold', 'warm'):
            data[mode].update(targets(model, data[mode]))
        results[model] = data
    for name, fixture in programs['cold'].items():
        if name.startswith('local-'):
            trial('local', name, 0, cold, fixture)
    return results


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
    programs = offline(args.base)
    if not args.run:
        print('Verified Phase 15 programs and identical 72 MHz Phase 14 image offline')
        return
    import serial
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output/'summary.json'
    trace = args.output/'executions.jsonl'
    summary = dict(physical_board=True, timer_hz=HZ, port=args.port, status='running',
                   supplied_bitstream_sha256=sha(args.base/'ushqyn.fs'),
                   inventories=inventories(args.base), repeats=args.repeats)
    save(path, summary)
    try:
        with trace.open('x') as stream, serial.Serial(args.port, 750000, timeout=5, write_timeout=5) as uart:
            client = BurstTiledClient(uart)
            summary['long_read'] = preflight(client)
            summary['models'] = screen(client, programs, args.repeats, stream)
        summary.update(status='passed', executions_sha256=sha(trace))
    except BaseException:
        summary['status'] = 'failed'
        raise
    finally:
        save(path, summary)
    print(path)


if __name__ == '__main__':
    main()
