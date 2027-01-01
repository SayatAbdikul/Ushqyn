"""Check every raw output and bank write against the frozen integer oracle."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from simulate import ROOT, bridge_sources
from tools.phase7.fixtures import CMD
from tools.phase7.release import EVIDENCE, check, read, sha, verify


def beats_per_group(cfg):
    """Expected issue cycles for one block of four pixels and four channels."""
    mode, stride = cfg[:2]
    k = int.from_bytes(cfg[10:12], 'little')
    check(mode in (0, 1, 2) and 0 < k <= 256, 'invalid mode or reduction length')
    if cfg[15] & 0x80:
        if mode == 1:
            check(k == 9 and stride == 1 and cfg[2] == cfg[3] == 1
                  and cfg[7] == cfg[9] == 5 and cfg[6] == cfg[8],
                  'invalid width-5 depthwise geometry')
            return 4
        # The compressed stem changes the input pitch but still reduces 28 terms.
        check(mode == 0 and k == 28 and cfg[4] == 5, 'invalid packed stem geometry')
    if mode == 2:
        return (k + 3) // 4
    if mode == 1:
        check(k == 9 and stride in (1, 2), 'unexpected depthwise geometry')
        return 6 if stride == 1 and cfg[7] == cfg[9] >= 4 else 9
    # A row padded to an even number of terms can only use all four
    # products if its padded length is a multiple of four.
    return (k + 3) // 4 if k % 4 in (0, 3) else (k + 1) // 2


def check_pool(raw, writes, cfg, desc, classifier):
    """A global pool emits one pixel and three zero-point slots per group."""
    last = bytes.fromhex(classifier['config'])
    check(desc['k'] == cfg[6] * cfg[7] and cfg[4] == cfg[5] == last[4]
          and cfg[8:10] == bytes([1, 1]) and last[6:10] == bytes([1] * 4)
          and cfg[15] == 1 and cfg[19] == 0 and last[0] == 0 and last[19] == 2
          and desc['oa'] == classifier['ia'] == int.from_bytes(last[13:15], 'little') * 16
          and desc['retained'] and len(raw) == classifier['input'] == cfg[5] * 16
          and classifier['k'] == cfg[5] * 4, 'invalid global pool geometry')
    padding = bytes([cfg[18]]) * 12
    for i in range(0, len(raw), 16):
        check(raw[i+4:i+16] == writes[i+4:i+16] == padding, 'pool padding mismatch')


def oracle_digest(blocks, reference):
    """Replay observed blocks in the oracle's original strip order.

    The oracle reuses some rows and recomputes others. Repeated rows must
    match, even when only one copy appears in the new schedule.
    """
    digest = hashlib.sha256()
    covered = set()
    for tile in reference['tiles']:
        raw, writes = bytearray(), bytearray()
        for offset in range(0, tile['pixels'], 4):
            key = tile['layer'], tile['first'] + offset
            check(key in blocks, f'missing output block {key}')
            covered.add(key)
            count, a, b = blocks[key]
            check(count == min(4, tile['pixels'] - offset), 'spatial coverage mismatch')
            raw.extend(a)
            writes.extend(b)
        check(len(raw) == tile['raw_bytes'] and len(writes) == tile['write_bytes'],
              'oracle stream length mismatch')
        digest.update(raw)
        digest.update(writes)
    check(covered == blocks.keys(), 'unmatched output block')
    check(digest.hexdigest() == reference['expected_sha256'],
          reference['fixture'] + ' layer output mismatch')
    return digest.hexdigest()


def compare(folder, trace, stream, reference):
    plan = read(folder/'tiles.json')
    commands = CMD.iter_unpack((folder/'commands.bin').read_bytes())
    runs = [pc for pc, cmd in enumerate(commands) if cmd[0] == 2]
    blocks = {}
    physical = hashlib.sha256()
    cycles = waits = retries = tags = written = padding = 0
    for i, (pc, desc) in enumerate(zip(runs, plan, strict=True)):
        row = json.loads(next(trace))
        cfg = bytes.fromhex(desc['config'])
        check(row['pc'] == pc and stream.read(20) == cfg[:20], f'{folder} loaded descriptor')
        check(desc['mode'] == cfg[0] and desc['k'] == int.from_bytes(cfg[10:12], 'little')
              and desc['oa'] == int.from_bytes(cfg[16:18], 'little') * 16,
              'inconsistent tile metadata')
        pixels = cfg[8] * cfg[9]
        groups = (pixels + 3) // 4
        first = desc['first']
        check(first % 4 == 0 and pixels > 0 and cfg[5] > 0, 'unaligned strip')
        check(row['accepted_beats'] == groups * cfg[5] * beats_per_group(cfg),
              f'{folder} unexpected beat count at RUN {pc}')
        raw_size = cfg[5] * 16
        write_size = raw_size // 4 if cfg[19] & 2 else raw_size
        check(row['raw_bytes'] == desc['output'] == raw_size * groups
              and row['write_bytes'] == write_size * groups, 'output length mismatch')
        raw = stream.read(row['raw_bytes'])
        writes = stream.read(row['write_bytes'])
        check(len(writes) == row['write_bytes'], 'truncated layer trace')
        physical.update(raw)
        physical.update(writes)
        if cfg[0] == 2:
            check(i == len(plan)-2, 'unexpected pooling position')
            check_pool(raw, writes, cfg, desc, plan[-1])
            padding += len(writes) // 4 * 3
        for j in range(groups):
            key = desc['layer'], first + 4*j
            block = (min(4, pixels - 4*j), raw[j*raw_size:(j+1)*raw_size],
                     writes[j*write_size:(j+1)*write_size])
            check(blocks.setdefault(key, block) == block, f'inconsistent repeated block {key}')
        cycles += row['engine_cycles']
        retries += row['bank_retry_cycles']
        waits += row['pipeline_wait_cycles']
        tags += row['tag_wait_cycles']
        written += row['write_bytes']
    return dict(fixture=folder.name, tiles=len(plan), output_sha256=oracle_digest(blocks, reference),
                stream_sha256=physical.hexdigest(), engine_cycles=cycles,
                pipeline_wait_cycles=waits, bank_retry_cycles=retries, tag_wait_cycles=tags,
                write_bytes=written, pool_padding_bytes=padding)


def capture(base, out):
    verify()
    inventory = read(base/'manifest.json')
    baseline = read(EVIDENCE/'layers.json')['results']
    check([i['name'] for i in inventory] == [b['fixture'] for b in baseline], 'fixture order')
    build = out.resolve()/'build'
    build.mkdir(parents=True, exist_ok=True)
    # Observe the actual UART client's DUT immediately before the active edge.
    source = (ROOT/'test/phase7/bridge.cpp').read_text()
    hook = '    dut.eval();\n    int out='
    check(source.count(hook) == 1, 'UART client step changed')
    (build/'observed_bridge.inc').write_text(source.replace(
        hook, '    dut.eval();\n    if (running) observe();\n    int out='))
    files = bridge_sources() + ['test/phase11/layers.cpp']
    deps = files + ['test/phase7/bridge.cpp', 'test/phase11/layers.py', 'test/phase11/simulate.py',
                    'hardware/releases/phase7/validation/layers.json']
    report = dict(physical_board=False, stall_seed=6063, results=[], status='running',
                  inventory_sha256=sha(base/'manifest.json'), sources={f: sha(ROOT/f) for f in deps})
    path = out/'report.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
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
            report['results'].append(compare(folder, trace, stream, old))
        check(not stream.read(1) and not trace.read(), 'unexpected trailing data')
    check(all(sha(ROOT/f) == h for f, h in report['sources'].items()), 'layer sources changed')
    check(sha(base/'manifest.json') == report['inventory_sha256'], 'changed programs')
    report['status'] = 'passed'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(sum(x['tiles'] for x in report['results']), 'tiles verified')


if __name__ == '__main__':
    capture(*map(Path, sys.argv[1:]))
