"""Compile exact paired 32-output tiles for the Phase 13 accelerator."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD, finish
from tools.phase7.release import check, read
from tools.phase11.programs import BIAS, DESC, WEIGHT, prepare as phase11
from tools.phase13.layout import kws_rows, rgb_rows, rgb_stem
from tools.phase12.programs import depthwise_rows, geometry
from tools.phase12.trim import fold_constants

WORK = ROOT/'work/phase13'
KWS = (0, 2, 4, 6, 8)
VWW = (10, 12, 14, 16, 18, 20)


def repack(weights, params, k, oc, zero):
    """Change the reduction origin and put 32 consecutive weights in one row."""
    check(k % 4 == oc % 4 == 0 and 0 < k <= 108 and 0 < oc <= 128 and
          zero in (-128, 83) and len(weights) == k*oc and len(params) == oc*8,
          'unsupported sparse shape')
    w = np.frombuffer(weights, np.int8).reshape(oc//4, k, 4).transpose(1, 0, 2).reshape(k, oc)
    p = np.frombuffer(params, '<i4').astype(np.int64).reshape(oc, 2)
    # Every prefix falls between the sums of negative and positive
    # extremes. This also bounds the reordered four channel lists.
    lo, hi = -128-zero, 127-zero
    neg = np.minimum(w, 0).sum(0)
    pos = np.maximum(w, 0).sum(0)
    bound = int(max((hi*pos+lo*neg).max(), -(lo*pos+hi*neg).min()))
    p[:, 0] += zero*(pos+neg)
    check(bound < 2**20 and np.abs(p[:, 0]).max()+bound < 2**31, 'sparse arithmetic range')
    padded = np.pad(w, ((0, 0), (0, -oc % 32)))
    packed = padded.reshape(k, -1, 32).transpose(1, 0, 2).tobytes()
    check(len(packed) <= 8192, 'sparse weight capacity')
    return packed, p.astype('<i4').tobytes(), bound


def sparse_tiles(tiles, commands, payload, model):
    def pages(dst):
        indices = [i for i, (op, _, d, _) in enumerate(commands) if op == 257 and d == dst]
        check(len(indices) == len(tiles), 'parameter pages')
        return indices

    weights, biases, desc = map(pages, (WEIGHT, BIAS, DESC))
    cfgs = [bytearray.fromhex(t['config']) for t in tiles]
    kws = model == 'kws'
    check(len(tiles) == (11 if kws else 33), 'original model schedule')
    packed = {}
    for i in KWS if kws else VWW:
        cfg, tile = cfgs[i], tiles[i]
        _, a, _, n = commands[weights[i]]
        _, b, _, m = commands[biases[i]]
        k, oc = tile['k'], 4*cfg[5]
        pixels = cfg[8]*cfg[9]
        zero = 83 if i == 0 else -128
        check(cfg[0] == 0 and cfg[19] == 0 and cfg[12] == zero % 256 and
              cfg[4]*4 == k and cfg[6:8] == cfg[8:10] and
              (pixels == 125 if kws else pixels % 4 == 0 and pixels <= 1024) and
              tile['input'] == ((pixels+3)//4)*4*k and
              tile['output'] == ((pixels+3)//4)*4*oc and
              (i == 0 or tiles[i-1]['oa'] == tile['ia'] and cfgs[i-1][0] == 1),
              'sparse descriptor mismatch')
        # Tile 10 writes below its source with a 2 KiB gap. It never
        # overwrites a future input. All other source ranges are disjoint.
        check(tile['oa'] >= tile['ia']+tile['input'] or
              (k == oc and tile['oa']+4*k <= tile['ia']), 'sparse alias')
        w, coeff, bound = repack(payload[a:a+n], payload[b:b+m], k, oc, zero)
        payload[b:b+m] = coeff
        cfg[19] |= 128
        if kws and i:
            cfgs[i-1][19] |= 64
            cfg[19] |= 64
            tiles[i-1]['vertical'] = tile['vertical'] = True
        packed[i] = w
        tile.update(sparse=True, weights=len(w), bound=bound)
    if not kws:
        # Weight banks alternate. Load the end of tile 16 during tile
        # 13, then load the prefix during tile 15 in that same page.
        check(len(packed[14]) == 4096 and len(packed[16]) == 7680 and
              len(packed[18]) == 6912, 'VWW page staging')
        packed[14] += packed[16][4096:]
        packed[16] = packed[16][:4096]
    for i, w in packed.items():
        pc = weights[i]
        op, a, d, n = commands[pc]
        if len(w) != n:
            a = {14: 98304, 16: 106496, 18: 114688}[i]
            check(a+len(w) <= 131072 and not any(payload[a:a+len(w)]), 'occupied weight pages')
        check(all(j == pc or o != 257 or start+length <= a or start >= a+len(w)
                  for j,(o,start,_,length) in enumerate(commands)), 'shared weight pages')
        payload[a:a+len(w)] = w
        commands[pc] = (op, a, d, len(w))
        tiles[i]['weight_dma'] = len(w)
    for tile, cfg, pc in zip(tiles, cfgs, desc, strict=True):
        _, a, _, n = commands[pc]
        check(n == 24 and payload[a:a+n].hex() == tile['config'], 'stale descriptor')
        payload[a:a+n] = cfg
        tile['config'] = cfg.hex()


def prepare(base):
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
                sparse_tiles(tiles, commands, payload, model)
            depthwise_rows(tiles, commands, payload)
            rgb_stem(tiles, commands, payload)
            inputs = rgb_rows(inputs)
        elif original:
            sparse_tiles(tiles, commands, payload, model)
            inputs = kws_rows(inputs)
            pc, = [j for j,(op,a,b,n) in enumerate(commands) if op==257 and b<0x8000]
            check(commands[pc] == (257,0,0,5120), 'KWS activation transfer')
            commands[pc] = (257,0,0,len(inputs))
            tiles[0]['input'] = len(inputs)
        descriptors = [a for op, a, d, n in commands if op == 257 and d == DESC and n == 24]
        for tile, addr in zip(tiles, descriptors, strict=True):
            cfg = bytearray.fromhex(tile['config'])
            check(cfg == payload[addr:addr+24] and not any(cfg[20:]), 'occupied geometry slot')
            if tile.get('sparse'):
                cfg[20:] = (2*((cfg[8]*cfg[9]+3)//4)-1).to_bytes(4, 'little')
            else:
                cfg[20:] = geometry(cfg)
            payload[addr:addr+24] = cfg
            tile['config'] = cfg.hex()
        code = b''.join(CMD.pack(*r) for r in commands) + bytes(16)
        row = finish(out, name, model, code, bytes(payload),
                     inputs, files['output.bin'], meta['score_scale'],
                     dict(meta['source'], phase=13, omitted_channels=dropped,
                          vww_weight_staging=model == 'vww' and original,
                          vww_rgb_reuse=model == 'vww', sparse32=original,
                          vww_depthwise_rows=model == 'vww'), fast=True)
        for key in files.keys() - {'commands.bin', 'payload.bin', 'input.bin'}:
            check(row['hashes'][key] == meta['hashes'][key], f'changed {name}/{key}')
        (out/name/'tiles.json').write_text(json.dumps(tiles, indent=2)+'\n')
        result.append(row)
    (out/'manifest.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    load_fixtures(out, fast=True)
    return result


if __name__ == '__main__':
    print('Compiled', len(prepare(WORK)), 'programs')
