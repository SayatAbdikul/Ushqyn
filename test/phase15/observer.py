"""Compare raw layer results and activation writes on the Phase 14 UART bridge."""
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.phase7.release import check
from tools.phase7.softmax import COMMAND

ROOT = Path(__file__).resolve().parents[2]
SEED = 6063


def instrument(build):
    """Add the Phase 14 non-driving monitor to a temporary client copy."""
    bridge = (ROOT/'test/phase7/bridge.cpp').read_text()
    step = '    dut.eval();\n    int out='
    check(bridge.count(step) == 1, 'changed UART step')
    (build/'observed_bridge.inc').write_text(bridge.replace(
        step, '    dut.eval();\n    if (running) observe();\n    int out='))
    monitor = (ROOT/'test/phase14/layers.cpp').read_text()
    # The reversed VWW strips have different external origins. The 13-bit
    # activation word address wraps on precisely those two circular buffers.
    origin = 'B(seq_dma_ext)==(tile.index==0 ? 0 : 16128)'
    address = 'unsigned offset=tile.base+destination(tile.writes.size());'
    check(monitor.count(origin) == monitor.count(address) == 1, 'changed Phase 14 observer')
    monitor = monitor.replace(origin, '(' + origin + ' || B(seq_dma_ext)==(tile.index==0 ? 11520 : 0))')
    monitor = monitor.replace(address, address + """
            if ((tile.index==4 && tile.base==25856) || (tile.index==6 && tile.base==17920))
                offset %= 32768;""")
    target = build/'layers.cpp'
    target.write_text(monitor)
    return target


def read_tiles(prefix, plan, rows):
    """Read the monitor output and check RUN order, descriptors and strip loads."""
    with prefix.with_suffix('.tiles').open() as trace, prefix.with_suffix('.bin').open('rb') as data:
        for (mode, path), row in zip(plan, rows, strict=True):
            cmd = list(COMMAND.iter_unpack((path/'commands.bin').read_bytes()))
            payload = (path/'payload.bin').read_bytes()
            launches = [i for i, c in enumerate(cmd) if c[0] == 2]
            descriptors = [payload[a:a+n] for op, a, d, n in cmd if op == 257 and d == 49152]
            physical = hashlib.sha256()
            tiles = []
            for i, (pc, desc) in enumerate(zip(launches, descriptors, strict=True)):
                entry = json.loads(trace.readline())
                check(pc == entry['pc'] and len(desc) == 24 and data.read(24) == desc,
                      f'{path.name} descriptor at tile {i}')
                if '-vww-' in path.name and i in (0, 4):
                    src = (11520, 0) if mode == 'cold' else (0, 16128)
                    dest, size = (4096, 16704) if i == 0 else (12544, 12096)
                    check(cmd[pc-1] == (257, src[i//4], dest, size)
                          and 0 < entry['rgb_stream_bytes'] <= size, 'changed RGB transfer')
                else:
                    check(entry['rgb_stream_bytes'] == 0, 'unexpected RGB transfer')
                pair = []
                for field in ('raw_bytes', 'write_bytes'):
                    block = data.read(entry[field])
                    check(0 < len(block) == entry[field], f'{path.name} truncated layer trace')
                    physical.update(block)
                    pair.append(block)
                tiles.append(pair)
            row.update(blocks=tiles, tiles=len(tiles), stream_sha256=physical.hexdigest())
        check(not trace.read() and not data.read(), 'extra layer trace data')
    return rows


def _compact(block, index):
    """Remove the known constant channel and three unused channels in OC4 order."""
    pixels = np.frombuffer(block, np.int8).reshape(9, 5, 4, 4).transpose(0, 2, 1, 3).reshape(36, 20)
    if index == 25:
        check(np.all(pixels[:, 12] == -122), 'incorrect constant depthwise output')
    keep = [j for j in range(17) if j != 12]
    return pixels[:, keep].reshape(9, 4, 4, 4).transpose(0, 2, 1, 3).tobytes()


def _match(old, new, model, reverse):
    """Compare bytes in engine order, accounting only for known compiler transformations."""
    if model == 'kws':
        check(len(old) == len(new) == 11, 'KWS tile count')
        for i, (before, after) in enumerate(zip(old, new)):
            if i in (0, 2, 4, 6, 8):
                # The final two padding pixels are absent from the single-pixel stream.
                check(len(before) == 8192 and len(after) == 8064, 'KWS sparse shape')
                before = before[:8064]
            check(before == after, f'KWS tile {i}')
        return

    check(model == 'vww' and len(old) == 33, 'VWW control tile count')
    if reverse:
        # Tiles 1 and 2 share one row between the two Phase 14 strips.
        for i, stride in enumerate((384, 384, 768, 384)):
            skip = stride if i in (1, 2) else 0
            check(new[i+4] + new[i] == old[i] + old[i+4][skip:], f'VWW strip pair {i}')
        check(new[8] + new[9] == old[8], 'VWW strip join')
        new = old[:9] + new[10:]
    if len(new) == 35:
        # Row splits cover 24 and 12 pixels. Both are full spatial quartets.
        for i, channels in ((20, 60), (17, 108)):
            check(len(new[i]) == 24*channels and len(new[i+1]) == 12*channels,
                  'VWW depthwise split shape')
            new[i:i+2] = [new[i] + new[i+1]]
    check(len(new) == 33, 'VWW tile count')
    for i, (before, after) in enumerate(zip(old, new)):
        if i in (24, 25):
            before = _compact(before, i)
        check(before == after, f'VWW tile {i}')


def compare(rows, pinned):
    """Anchor both candidate streams to the released physical trace digests."""
    hashes = {r['fixture']: r['stream_sha256'] for r in pinned['results']}
    controls = {}
    results = []
    for row in rows:
        name = row['fixture']
        tiles = row.pop('blocks')
        if row['mode'] == 'control':
            check(row['stream_sha256'] == hashes[name], 'Phase 14 layer replay mismatch '+name)
            controls[name] = tiles
            continue
        for j, field in enumerate(('compared_raw_bytes', 'compared_write_bytes')):
            blocks = [t[j] for t in tiles]
            row[field] = sum(map(len, blocks))
            _match([t[j] for t in controls[name]], blocks, name.split('-')[1], row['mode'] == 'cold')
        results.append(dict(row, status='passed'))
    return results
