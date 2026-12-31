"""Lower Phase 7 pool tiles to broadcast weights. Keep original model arithmetic."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD, finish
from tools.phase7.release import check, materialize, read

WORK = ROOT / 'work/phase8'


def broadcast_pool(code, payload, tiles):
    """Rewrite one global pool with a private, uniform, even-padded weight table.

    Inputs exclude the Softmax tail. The byte at offset 15 of the descriptor
    selects the low 32-bit weight word for every tap. DMA uses 8-byte beats.
    Reject unexpected references into the removed interval or shared tables.
    """
    rows = list(CMD.iter_unpack(code))
    runs = [i for i, r in enumerate(rows) if r[0] == 2]
    check(len(runs) == len(tiles), 'tile count')
    pools = [i for i, t in enumerate(tiles) if t['mode'] == 2]
    check(len(pools) == 1, 'expected one global pool')
    i = pools[0]
    first = runs[i-1]+1 if i else 0
    end = runs[i+1] if i+1 < len(runs) else len(rows)

    def unique_load(addr, start, stop):
        matches = [pc for pc in range(start, stop)
                   if rows[pc][0] == 257 and rows[pc][2] == addr]
        check(len(matches) == 1, f'expected private load at {addr:#x}')
        return matches[0]

    weight_pc = unique_load(0x8000, first, runs[i])
    desc_pc = unique_load(0xc000, first, runs[i])
    if i+1 < len(runs):
        unique_load(0x8000, runs[i]+1, end)
    _, start, _, length = rows[weight_pc]
    _, desc, _, size = rows[desc_pc]
    cfg = bytearray(payload[desc:desc+size])
    check(size == 24 and len(cfg) == size and cfg.hex() == tiles[i]['config']
          and cfg[0] == 2 and cfg[15] == 0, 'pool descriptor')
    k = int.from_bytes(cfg[10:12], 'little')
    groups = cfg[5]
    check(0 < k <= 256 and groups > 0 and k == tiles[i]['k']
          and length == tiles[i]['weights'] == groups * (k + k%2) * 4
          and length >= 8, 'pool geometry')
    # The even padding at the end of an odd reduction is never consumed.
    check(payload[start:start+length] == (b'\x01'*(k*4) + bytes(4*(k%2)))*groups,
          'pool is not an all-ones reduction')
    cfg[15] = 1
    data = bytearray(payload)
    data[desc:desc+size] = cfg
    removed = length-8
    del data[start+8:start+length]
    tiles[i] = dict(tiles[i], config=cfg.hex(), weights=8)
    for pc, (op, addr, internal, n) in enumerate(rows):
        if pc == weight_pc:
            rows[pc] = (op, addr, internal, 8)
        elif op in (1, 257) and addr+n > start:
            check(op == 257 and addr >= start+length, 'pool storage alias')
            rows[pc] = (op, addr-removed, internal, n)
    return b''.join(CMD.pack(*r) for r in rows), bytes(data)


def compile_fixtures(src, out):
    check(src.resolve() != out.resolve(), 'use a separate output directory')
    result = []
    for f in load_fixtures(src, fast=True):
        meta = f.row
        name = meta['name']
        tiles = read(src/name/'tiles.json')
        control = f.files['commands.bin'][:-96] + bytes(CMD.size)
        code, data = broadcast_pool(control, f.files['payload.bin'][:meta['table_ext']], tiles)
        row = finish(out, name, meta['model'], code, data, f.files['input.bin'],
                     f.files['output.bin'], meta['score_scale'],
                     dict(meta['source'], pool_broadcast=True), fast=True)
        for key in ('input.bin', 'output.bin', 'probabilities.bin'):
            check(meta['hashes'][key] == row['hashes'][key], f'changed {name}/{key}')
        (out/name/'tiles.json').write_text(json.dumps(tiles, indent=2)+'\n')
        result.append(row)
    (out/'manifest.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    load_fixtures(out, fast=True)
    return result


def prepare(base):
    materialize(base/'baseline')
    return compile_fixtures(base/'baseline/programs', base/'programs')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=WORK)
    args = p.parse_args()
    print('Compiled', len(prepare(args.output)), 'programs in', args.output)
