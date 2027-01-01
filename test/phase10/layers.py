"""Compare every output pair and bank write with frozen independent reference digests."""
import hashlib
from pathlib import Path
import json
import subprocess
import sys

from simulate import ROOT, bridge_sources
from tools.phase7.fixtures import CMD
from tools.phase7.release import EVIDENCE, check, read, sha, verify


def capture(base, out):
    verify()
    inventory = read(base/'manifest.json')
    baseline = read(EVIDENCE/'layers.json')['results']
    check([i['name'] for i in inventory] == [b['fixture'] for b in baseline], 'fixture order')
    build = out.resolve()/'build'
    build.mkdir(parents=True, exist_ok=True)
    # Inject a read-only sample just before the rising edge, as in Phase 7.
    source = (ROOT/'test/phase7/bridge.cpp').read_text()
    hook = '    dut.eval();\n    int out='
    check(source.count(hook) == 1, 'UART client step changed')
    (build/'observed_bridge.inc').write_text(source.replace(
        hook, '    dut.eval();\n    if (running) observe();\n    int out='))
    files = bridge_sources() + ['test/phase9/layers.cpp']
    report = dict(physical_board=False, stall_seed=6063, results=[],
                  inventory_sha256=sha(base/'manifest.json'),
                  sources={f: sha(ROOT/f) for f in files + [
                      'test/phase7/bridge.cpp', 'test/phase10/layers.py']})
    top = 'phase7_uart_burst_bridge'
    with (out/'build.log').open('w') as log:
        subprocess.run(['verilator', '--cc', '--exe', '--build', '--assert', '-j', '2',
                        '--public-flat-rw', '--top-module', top, '--Mdir', build,
                        '-Wno-fatal', *(ROOT/f for f in files)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    paths = [base/item['name'] for item in inventory]
    subprocess.run([build/('V'+top), '6063', '41', out/'runs', *paths], check=True)
    with (out/'runs.tiles').open() as trace, (out/'runs.bin').open('rb') as stream:
        for folder, old in zip(paths, baseline, strict=True):
            digest = hashlib.sha256()
            cycles = waits = retries = 0
            commands = CMD.iter_unpack((folder/'commands.bin').read_bytes())
            runs = [pc for pc, cmd in enumerate(commands) if cmd[0] == 2]
            for pc, desc, expected in zip(runs, read(folder/'tiles.json'), old['tiles'], strict=True):
                row = json.loads(next(trace))
                check(stream.read(20) == bytes.fromhex(desc['config'])[:20],
                      f'{folder} loaded descriptor')
                check(row['pc'] == pc, 'incorrect RUN position')
                beats = expected['accepted_beats']
                if desc['mode'] == 0 and desc['k'] % 4 in (0, 3):
                    beats //= 2
                check(row['accepted_beats'] == beats, f'{folder} unexpected beat count')
                for key in ('raw_bytes', 'write_bytes'):
                    check(row[key] == expected[key], f'{folder} changed {key}')
                check(desc.get('strip_retained') or desc['oa'] == expected['output_base'],
                      'unexpected change to bank base')
                digest.update(stream.read(row['raw_bytes'] + row['write_bytes']))
                cycles += row['engine_cycles']
                retries += row['bank_retry_cycles']
                waits += row['pipeline_wait_cycles']
            check(digest.hexdigest() == old['expected_sha256'], f'{folder} tile mismatch')
            report['results'].append(dict(fixture=folder.name, tiles=len(old['tiles']),
                                          output_sha256=digest.hexdigest(),
                                          engine_cycles=cycles, pipeline_wait_cycles=waits,
                                          bank_retry_cycles=retries,
                                          write_bytes=old['summary']['write_bytes']))
        check(not stream.read(1) and not trace.read(), 'unexpected trailing data')
    report['status'] = 'passed'
    (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(sum(x['tiles'] for x in report['results']), 'tiles verified')


if __name__ == '__main__':
    capture(*map(Path, sys.argv[1:]))
