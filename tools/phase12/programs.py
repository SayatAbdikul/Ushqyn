"""Derive Phase 12 schedules from the checked Phase 11 program stream."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD, finish
from tools.phase7.release import check, read
from tools.phase11.programs import DESC, WEIGHT, prepare as phase11
from tools.phase12.layout import compact, expand, rgb_stem
from tools.phase12.trim import fold_constants

WORK = ROOT/'work/phase12'


def geometry(cfg):
    """Precompute the 32-bit descriptor extension used by the issue stage."""
    mode, stride, top, left, groups, _, _, iw, oh, ow = cfg[:10]
    pixels = oh*ow
    check(0 < pixels < 2048, 'output pixel count overflow')
    word = pixels
    if mode == 1:
        check(stride in (1, 2) and 0 < ow <= iw and cfg[10:12] == bytes([9, 0]),
              'unsupported depthwise geometry')
        reuse = cfg[15] & 128 or (stride == 1 and iw == ow and iw >= 4)
        # The low two bits of a spatial position select the bank. A group
        # of four spatial positions advances by one full channel pitch.
        start = -top*iw-left
        origin = -(start//4)*groups
        jump = ((iw-(0 if reuse else 2))//4)*groups
        line = ((iw-ow+1)*stride//4)*groups
        check(0 <= origin < 128 and 0 <= jump < 64 and 0 <= line < 64,
              'depthwise row offset overflow')
        word |= (origin << 11) | ((start & 3) << 18) | (jump << 20) | (line << 26)
    return word.to_bytes(4, 'little')


def depthwise_rows(tiles, commands, payload):
    from tools.phase12.depthwise import row_schedule

    # Phase 11 allocated private descriptors and padded weight pages below
    # the first score slot. Append new pages after the last live transfer.
    cursor = max(a+n for op,a,_,n in commands if op == 257 and a < 131072)

    def allocate(block, align=64, offset=0):
        nonlocal cursor
        start = cursor + (offset-cursor) % align
        cursor = start + len(block)
        check(65536 <= start and cursor <= 131072 and not any(payload[start:cursor]),
              'depthwise parameter overflow')
        payload[start:cursor] = block
        return start

    weights = [j for j,r in enumerate(commands) if r[0] == 257 and r[2] == WEIGHT]
    desc = [a for op,a,d,n in commands if op == 257 and d == DESC and n == 24]
    for i,(tile,pc,addr) in enumerate(zip(tiles, weights, desc, strict=True)):
        cfg = bytearray.fromhex(tile['config'])
        check(payload[addr:addr+24] == cfg, 'stale descriptor')
        commands[pc] = row_schedule(i, tile, cfg, commands[pc], payload, allocate)
        payload[addr:addr+24] = cfg
        tile['config'] = cfg.hex()


def stage_weights(tiles, commands, payload):
    """Use the spare end of tile 14's weight page for tile 16.

    Each RUN toggles the active weight page. The intervening depthwise
    tile uses the other page, so only the prefix needs a later transfer.
    The two loads keep their original positions and total byte count.
    """
    pcs = [j for j, (op, _, dst, _) in enumerate(commands) if op == 257 and dst == WEIGHT]
    runs = [j for j, row in enumerate(commands) if row[0] == 2]
    check(len(pcs) == len(runs) == len(tiles) == 33
          and runs[13] < pcs[14] < runs[14] < pcs[15] < runs[15] < pcs[16] < runs[16],
          'VWW weight page lifetime')
    _, first, _, prefix = commands[pcs[14]]
    _, second, _, total = commands[pcs[16]]
    check(prefix == tiles[14]['weights'] == 3840 and total == tiles[16]['weights'] == 6480,
          'VWW weight sizes')
    # Place the combined page in the unused space below the score slot.
    addr = 98304
    check(addr+total <= len(payload) and not any(payload[addr:addr+total])
          and all(a+n <= addr or a >= addr+total for op,a,_,n in commands if op in (1, 257)),
          'occupied weight staging region')
    payload[addr:addr+total] = payload[first:first+prefix] + payload[second+prefix:second+total]
    commands[pcs[14]] = (257, addr, WEIGHT, total)
    commands[pcs[16]] = (257, second, WEIGHT, prefix)
    tiles[14]['weight_dma'] = total
    tiles[16]['weight_dma'] = prefix


def prepare(base, *, sparse=True, depthwise=True):
    phase11(base/'baseline')
    src, out = base/'baseline/programs', base/'programs'
    result = []
    for f in load_fixtures(src, fast=True):
        meta, files = f.row, f.files
        name, model = meta['name'], meta['model']
        tiles = read(src/name/'tiles.json')
        commands = list(CMD.iter_unpack(files['commands.bin'][:-96]))
        payload = bytearray(files['payload.bin'][:meta['table_ext']])
        original = meta['source']['kind'] == 'upstream'
        dropped = 0
        inputs = files['input.bin']
        if model == 'vww':
            if original:
                dropped = fold_constants(tiles, commands, payload)
                stage_weights(tiles, commands, payload)
            if depthwise:
                depthwise_rows(tiles, commands, payload)
            rgb_stem(tiles, commands, payload)
            inputs = compact(inputs)
            check(expand(inputs) == files['input.bin'], f'changed {name} windows')
        elif original and sparse:
            from tools.phase12.sparse import sparse_pointwise
            sparse_pointwise(tiles, commands, payload)
        descriptors = [a for op, a, d, n in commands if op == 257 and d == DESC and n == 24]
        for tile, addr in zip(tiles, descriptors, strict=True):
            cfg = bytearray.fromhex(tile['config'])
            check(cfg == payload[addr:addr+24] and not any(cfg[20:]), 'occupied geometry slot')
            cfg[20:] = geometry(cfg)
            payload[addr:addr+24] = cfg
            tile['config'] = cfg.hex()
        code = b''.join(CMD.pack(*r) for r in commands) + bytes(16)
        row = finish(out, name, model, code, bytes(payload),
                     inputs, files['output.bin'], meta['score_scale'],
                     dict(meta['source'], phase=12, omitted_channels=dropped,
                          vww_weight_staging=model == 'vww' and original,
                          vww_rgb_reuse=model == 'vww',
                          kws_sparse=model == 'kws' and original and sparse,
                          vww_depthwise_rows=model == 'vww' and depthwise), fast=True)
        for key in files.keys() - {'commands.bin', 'payload.bin', 'input.bin'}:
            check(row['hashes'][key] == meta['hashes'][key], f'changed {name}/{key}')
        (out/name/'tiles.json').write_text(json.dumps(tiles, indent=2)+'\n')
        result.append(row)
    (out/'manifest.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    load_fixtures(out, fast=True)
    return result


if __name__ == '__main__':
    print('Compiled', len(prepare(WORK)), 'programs')
