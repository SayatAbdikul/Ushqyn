"""Schedule inactive-page parameter transfers across Phase 8 engine waits."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD, finish
from tools.phase7.release import check, read
from tools.phase8.programs import prepare as phase8
from tools.phase9.retention import retain

WORK = ROOT / 'work/phase9'
WAIT = (259, 0, 0, 0)
RUN = (2, 0, 0x80000000, 0)


def bank_layout(code, data, tiles):
    """Fold one row bit into bank bit zero at both ends of a retained edge."""
    rows = list(CMD.iter_unpack(code))
    payload = bytearray(data)
    desc = [a for op, a, b, n in rows if op == 257 and b == 0xc000 and n == 24]
    check(len(set(desc)) == len(desc) == len(tiles), 'private descriptors required')
    configs = [bytearray.fromhex(t['config']) for t in tiles]
    for i, cfg in enumerate(configs):
        check(cfg[15] <= 1 and cfg == payload[desc[i]:desc[i]+24], 'unexpected descriptor')
        cfg[13:15] = (tiles[i]['ia']//16).to_bytes(2, 'little')
        cfg[16:18] = (tiles[i]['oa']//16).to_bytes(2, 'little')
        if not i or tiles[i-1].get('strip_retained') or cfg[:2] != bytes([1, 2]) or not tiles[i-1]['retained']:
            continue
        # Consecutive spatial blocks advance by pitch rows. Its lowest set
        # bit toggles on every block, independent of base and channel index.
        pitch = cfg[4]
        mask = {1: 1, 4: 2, 8: 4}.get(pitch & -pitch, 0)
        check(tiles[i-1]['oa'] == tiles[i]['ia'] and configs[i-1][5] == pitch
              and tiles[i-1]['output'] == tiles[i]['input'], 'invalid retained edge')
        configs[i-1][15] |= mask << 4
        cfg[15] |= mask << 1
    for tile, addr, cfg in zip(tiles, desc, configs):
        payload[addr:addr+24] = cfg
        tile['config'] = cfg.hex()
    return bytes(payload)


def schedule(code, tiles):
    """Advance complete, immutable weight, bias and shift loads by one tile."""
    rows = list(CMD.iter_unpack(code))
    runs = [i for i, row in enumerate(rows) if row == RUN]
    check(len(runs) == len(tiles) > 0, 'RUN count')
    stores = [(a, a+n) for op, a, _, n in rows if op == 1]
    for i, (pc, tile) in enumerate(zip(runs, tiles)):
        check(rows[pc+1] == WAIT, 'expected engine fence')
        start = runs[i-1]+2 if i else 0
        block = rows[start:pc]
        params = [row for row in block if row[0] == 257 and 0x8000 <= row[2] < 0xaa00]
        groups = bytes.fromhex(tile['config'])[5]
        required = [(0x8000, tile['weights']), (0xa000, groups*32), (0xa800, groups*8)]
        check([(b, n) for _, _, b, n in params] == required, 'incomplete parameter page')
        for _, a, b, n in params:
            check(n and not (a | n) & 7 and n <= {0x8000:8192, 0xa000:2048, 0xa800:512}[b],
                  'invalid parameter transfer')
            check(all(a+n <= lo or a >= hi for lo, hi in stores), 'mutable parameter storage')
        if i:
            # Keep every other DMA and the next descriptor behind the fence.
            rows[start-1:pc] = params + [WAIT] + [r for r in block if r not in params]
    return b''.join(CMD.pack(*r) for r in rows)


def prepare(base):
    phase8(base/'baseline')
    src, out = base/'baseline/programs', base/'programs'
    result = []
    for f in load_fixtures(src, fast=True):
        meta, files = f.row, f.files
        name = meta['name']
        tiles = read(src/name/'tiles.json')
        control = retain(files['commands.bin'][:-96]+bytes(16), tiles)
        code = schedule(control, tiles)
        data = bank_layout(code, files['payload.bin'][:meta['table_ext']], tiles)
        row = finish(out, name, meta['model'], code, data,
                     files['input.bin'], files['output.bin'], meta['score_scale'],
                     dict(meta['source'], parameter_prefetch=True, bank_swizzle=True), fast=True)
        for key in files.keys() - {'commands.bin', 'payload.bin'}:
            check(row['hashes'][key] == meta['hashes'][key], f'changed {name}/{key}')
        (out/name/'tiles.json').write_text(json.dumps(tiles, indent=2)+'\n')
        result.append(row)
    (out/'manifest.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    load_fixtures(out, fast=True)
    return result


if __name__ == '__main__':
    print('Compiled', len(prepare(WORK)), 'programs')
