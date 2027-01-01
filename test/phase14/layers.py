"""Check every raw output and bank write against the frozen integer oracle."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from simulate import ROOT, bridge_sources
from tools.phase7.fixtures import CMD
from tools.phase7.release import EVIDENCE, check, read, sha, verify
from tools.phase13.layout import expand_kws


def beats_per_group(cfg):
    """Expected issue cycles for one block of four pixels and four channels."""
    mode, stride = cfg[:2]
    k = int.from_bytes(cfg[10:12], 'little')
    check(mode in (0, 1, 2) and 0 < k <= 256, 'invalid mode or reduction length')
    if cfg[15] & 0x80:
        if mode == 1:
            # Width, groups of four channels, bank permutation, top padding.
            geometry = (cfg[7], cfg[4], (cfg[15] >> 1) & 7, cfg[2])
            check(k == 9 and stride == cfg[3] == 1 and cfg[7] == cfg[9]
                  and cfg[4] == cfg[5] and geometry in (
                      (5, 16, 0, 1), (48, 2, 3, 1), (48, 2, 3, 0),
                      (24, 8, 5, 1), (12, 16, 5, 1)),
                  'invalid four-beat depthwise geometry')
            return 4
        # The compressed stem changes the input pitch but still reduces 28 terms.
        check(mode == 0 and k == 28 and cfg[4] == 3, 'invalid packed stem geometry')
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


def sparse_order(data, groups):
    """Rebuild four-pixel rows for single-pixel and paired output streams."""
    width = 1 if groups > 8 else 2
    words = np.frombuffer(data, np.uint8).reshape(-1, 4 // width, groups, width, 4)
    return words.transpose(0, 2, 1, 3, 4).tobytes()


def sparse_beats(data, cfg, pixels):
    """Count accepted issues from the input, including the 16-cycle drain floor."""
    x = np.frombuffer(data, np.uint8).reshape(-1, cfg[4], 4, 4)
    x = x.transpose(0, 2, 1, 3).reshape(-1, cfg[4]*4)
    mask = x != cfg[12]
    mask[pixels:] = False
    if cfg[5] > 8:
        terms = mask.sum(1)
        blocks = (cfg[5] + 15) // 16
    else:
        terms = mask.reshape(-1, 2, cfg[4]*4).any(1).sum(1)
        blocks = 1
    return int(np.maximum(16, terms).sum()) * blocks


def compare(folder, trace, stream, reference):
    plan = read(folder/'tiles.json')
    commands = list(CMD.iter_unpack((folder/'commands.bin').read_bytes()))
    runs = [pc for pc, cmd in enumerate(commands) if cmd[0] == 2]
    blocks = {}
    physical = hashlib.sha256()
    cycles = waits = retries = tags = written = padding = streamed = 0
    previous = None
    for i, (pc, desc) in enumerate(zip(runs, plan, strict=True)):
        row = json.loads(next(trace))
        cfg = bytes.fromhex(desc['config'])
        check(row['pc'] == pc and stream.read(24) == cfg, f'{folder} loaded descriptor')
        check(desc['mode'] == cfg[0] and desc['k'] == int.from_bytes(cfg[10:12], 'little')
              and desc['oa'] == int.from_bytes(cfg[16:18], 'little') * 16,
              'inconsistent tile metadata')
        pixels = cfg[8] * cfg[9]
        groups = (pixels + 3) // 4
        first = desc['first']
        check(first % 4 == 0 and pixels > 0 and cfg[5] > 0, 'unaligned strip')
        if cfg[0] == 0 and cfg[15] & 128:
            # A few beats can arrive before the launch edge. The remainder
            # must overlap this RUN under the seeded bridge stalls.
            strip = {0: (0, 0x1000, 16704), 4: (16128, 0x3100, 12096)}.get(i)
            check('-vww-' in folder.name and strip is not None and pc > 0
                  and commands[pc-1] == (257, *strip)
                  and (desc['input_ext'], desc['ia'], desc['input']) == strip
                  and 0 < row['rgb_stream_bytes'] <= desc['input'], 'invalid RGB stream')
            streamed += row['rgb_stream_bytes']
        else:
            check(row['rgb_stream_bytes'] == 0, 'unexpected activation load during RUN')
        if cfg[19] & 128:
            inputs = previous if i else (folder/'input.bin').read_bytes()
            check(desc.get('sparse') and (not i or plan[i-1]['oa'] == desc['ia'])
                  and len(inputs) == desc['input'], 'invalid sparse inputs')
            beats = sparse_beats(inputs if i else expand_kws(inputs), cfg, pixels)
        elif cfg[0] == 1 and cfg[15] & 128 and cfg[1] == 2:
            check((cfg[7], cfg[9], cfg[4]) in ((48, 24, 4), (24, 12, 8))
                  and cfg[4] == cfg[5] and cfg[2] == cfg[3] == 0 and desc['k'] == 9,
                  'invalid stride-two row geometry')
            # Nine taps for the first block, six for each subsequent one.
            beats = cfg[5]*cfg[8]*(6*(cfg[9]//4)+3)
        else:
            beats = groups * cfg[5] * beats_per_group(cfg)
        check(row['accepted_beats'] == beats,
              f"{folder} unexpected beat count at RUN {pc}: {row['accepted_beats']} != {beats}")
        raw_size = cfg[5] * 16
        write_size = raw_size // 4 if cfg[19] & 2 else raw_size
        check(row['raw_bytes'] == desc['output'] == raw_size * groups
              and row['write_bytes'] == write_size * groups, 'output length mismatch')
        raw = stream.read(row['raw_bytes'])
        writes = stream.read(row['write_bytes'])
        check(len(writes) == row['write_bytes'], 'truncated layer trace')
        physical.update(raw)
        physical.update(writes)
        if cfg[19] & 128:
            raw, writes = sparse_order(raw, cfg[5]), sparse_order(writes, cfg[5])
        previous = writes
        if cfg[0] == 2:
            check(i == len(plan)-2, 'unexpected pooling position')
            check_pool(raw, writes, cfg, desc, plan[-1])
            padding += len(writes) // 4 * 3
        # Reconstruct only channels proved constant by the compiler. Keep the
        # physical trace and byte counts at their actual lengths above.
        removed = desc.get('omitted_channels', 0)
        if removed:
            check(i in (len(plan)-3, len(plan)-2) and cfg[18] == 128
                  and plan[-3]['omitted_channels'] == plan[-2]['omitted_channels']
                  and removed > 0 and removed % 4 == 0, 'invalid omitted suffix')
        suffix = bytes([128]) * (4 * removed)
        for j in range(groups):
            key = desc['layer'], first + 4*j
            block = (min(4, pixels - 4*j), raw[j*raw_size:(j+1)*raw_size] + suffix,
                     writes[j*write_size:(j+1)*write_size] + suffix)
            check(blocks.setdefault(key, block) == block, f'inconsistent repeated block {key}')
        cycles += row['engine_cycles']
        retries += row['bank_retry_cycles']
        waits += row['pipeline_wait_cycles']
        tags += row['tag_wait_cycles']
        written += row['write_bytes']
    return dict(fixture=folder.name, tiles=len(plan), output_sha256=oracle_digest(blocks, reference),
                stream_sha256=physical.hexdigest(), engine_cycles=cycles,
                pipeline_wait_cycles=waits, bank_retry_cycles=retries, tag_wait_cycles=tags,
                write_bytes=written, pool_padding_bytes=padding, rgb_stream_bytes=streamed)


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
    files = bridge_sources() + ['test/phase14/layers.cpp']
    deps = files + ['test/phase7/bridge.cpp', 'test/phase14/layers.py', 'test/phase14/simulate.py',
                    'tools/phase12/trim.py', 'tools/phase13/layout.py',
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
