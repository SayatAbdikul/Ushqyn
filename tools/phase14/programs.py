"""Compile 64-channel sparse rows and schedule VWW strip downloads."""
import json
import struct
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD, finish
from tools.phase7.release import check, read
from tools.phase11.programs import BIAS, DESC, SHIFT, WEIGHT, prepare as phase11
from tools.phase13.layout import kws_rows, rgb_rows, rgb_stem
from tools.phase12.programs import depthwise_rows, geometry
from tools.phase12.trim import fold_constants

WORK = ROOT/'work/phase14'
KWS = (0, 2, 4, 6, 8)
VWW = (10, 12, 14, 16, 18, 20)


def repack(weights, params, k, oc, zero):
    """Rebase the bias and arrange one 64-byte row per input channel."""
    check(k % 4 == oc % 4 == 0 and 0 < k <= 108 and 32 <= oc <= 128 and (oc != 32 or k <= 60) and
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
    if oc == 32:
        # The two pixels use the same weights. Interleave the copies in
        # groups of four channels to match the accumulator drain order.
        packed = np.repeat(w.reshape(k, 8, 4), 2, axis=1).tobytes()
    else:
        padded = np.pad(w, ((0, 0), (0, -oc % 64)))
        packed = padded.reshape(k, -1, 64).transpose(1, 0, 2).tobytes()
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
        packed[i] = w
        tile.update(sparse=True, single_pixel=oc>32, weights=len(w), bound=bound)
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
            # The score store starts at 131072. Keep both enlarged
            # paired tiles beyond that address, even on repeated runs.
            a = {10: 139264, 14: 98304, 16: 106496, 18: 114688, 20: 147456}[i]
            check(a+len(w) <= len(payload) and not any(payload[a:a+len(w)]), 'occupied weight pages')
        check(all(j == pc or o not in (1, 257) or start+length <= a or start >= a+len(w)
                  for j,(o,start,_,length) in enumerate(commands)), 'shared weight pages')
        payload[a:a+len(w)] = w
        commands[pc] = (op, a, d, len(w))
        tiles[i]['weight_dma'] = len(w)
    for tile, cfg, pc in zip(tiles, cfgs, desc, strict=True):
        _, a, _, n = commands[pc]
        check(n == 24 and payload[a:a+n].hex() == tile['config'], 'stale descriptor')
        payload[a:a+n] = cfg
        tile['config'] = cfg.hex()


def stream_rgb(commands):
    """Place each descriptor before its strip load, with RUN immediately after."""
    launches = [pc for pc, cmd in enumerate(commands) if cmd[0] == 2]
    loads = [pc for pc, (op, _, dst, _) in enumerate(commands) if op == 257 and dst < WEIGHT]
    check(len(loads) == 2 and len(launches) >= 5, 'VWW strip count')
    for pc, (tile, ext, dst, size) in zip(loads, ((0, 0, 4096, 16704), (4, 16128, 12544, 12096))):
        check(launches[tile] == pc+2 and commands[pc] == (257, ext, dst, size)
              and commands[pc+1][0] == 257 and commands[pc+1][2:] == (DESC, 24)
              and commands[pc+2] == (2, 0, 0x80000000, 0), 'VWW strip order')
        commands[pc], commands[pc+1] = commands[pc+1], commands[pc]


def check_streams(commands, tiles):
    """Only issue a concurrent activation load for the two packed RGB windows."""
    launches = [pc for pc, cmd in enumerate(commands) if cmd[0] == 2]
    for tile, pc in zip(tiles, launches, strict=True):
        op, src, dst, size = commands[pc-1]
        if op != 257 or (dst, size) not in ((4096, 16704), (12544, 12096)):
            continue
        cfg = bytes.fromhex(tile['config'])
        height, address, output = (28, 0, 768) if dst == 4096 else (20, 16128, 11520)
        check(src == address and tile['ia'] == dst and tile['oa'] == output and
              cfg[:12] == bytes([0, 1, 0, 0, 3, 2, height, 48, height, 48, 28, 0]) and
              int.from_bytes(cfg[13:15], 'little')*16 == dst and cfg[15] == 0xb0 and
              int.from_bytes(cfg[16:18], 'little')*16 == output and
              int.from_bytes(cfg[20:], 'little') == height*48, 'unsafe RGB overlap')


def pack_coefficients(commands, payload):
    """Fold the four byte shifts from each group into its four 64-bit words."""
    dma = [(i, src, dst, n) for i, (op, src, dst, n) in enumerate(commands) if op == 257]
    biases = [(i, src, n) for i, src, dst, n in dma if dst == BIAS]
    shifts = [(i, src, n) for i, src, dst, n in dma if dst == SHIFT]
    check(len(biases) == len(shifts) > 0, 'coefficient page count')
    check(all(dst+n <= BIAS or dst >= SHIFT+512 or dst in (BIAS, SHIFT)
              for _, _, dst, n in dma), 'unaligned coefficient page')
    pages = {}
    for (i, src, n), (j, shift_src, m) in zip(biases, shifts):
        check(j == i+1 and n == 4*m and 0 < n <= 2048 and n % 32 == 0,
              'coefficient page shape or order')
        for a, size, target in ((src, n, BIAS), (shift_src, m, SHIFT)):
            check(a >= 0 and a % 8 == 0 and a+size <= len(payload), 'coefficient page range')
            check(all(op not in (1, 257) or x+length <= a or x >= a+size
                      or (op == 257 and (x, dst, length) == (a, target, size))
                      for op, x, dst, length in commands), 'shared coefficient range')
        packed = bytearray(n)
        for channel in range(n//8):
            bias, multiplier = struct.unpack_from('<iI', payload, src+8*channel)
            group, lane = divmod(channel, 4)
            offset = shift_src+8*group+lane
            shift = payload[offset]
            check(multiplier < 1 << 31 and shift < 64 and payload[offset+4] == 0,
                  'coefficient multiplier or shift')
            # Normal biases use a signed 26-bit code. The escape code
            # restores sign bit 31, bit 30 and the low 25 bits exactly.
            low = bias & 0x1ffffff
            if -(1 << 25) <= bias < (1 << 25):
                code = bias & 0x3ffffff
            else:
                code = 1 << 26 | ((bias >> 5) & (1 << 25)) | low
            q = (shift >> 5) << 63 | multiplier << 32 | (shift & 31) << 27 | code
            if q & (1 << 26):
                restored = -(1 << 31) + ((q & (1 << 25)) << 5) + (q & 0x1ffffff)
            else:
                restored = (q & 0x1ffffff) - (q & (1 << 25))
            check((restored, (q >> 32) & 0x7fffffff, (q >> 63) << 5 | ((q >> 27) & 31))
                  == (bias, multiplier, shift), 'inexact coefficient encoding')
            struct.pack_into('<Q', packed, 8*channel, q)
        # Compare repeated transfers against the unchanged source. Avoid
        # mutating either argument until every page has passed validation.
        check(pages.setdefault(src, packed) == packed, 'inconsistent reused coefficients')
    for src, packed in pages.items():
        payload[src:src+len(packed)] = packed
    commands[:] = [cmd for cmd in commands if not (cmd[0] == 257 and cmd[2] == SHIFT)]


def group_parameters(commands, payload):
    """Keep the next descriptor in the last 64-byte coefficient line."""
    # Use an unused part of the pre-table region. Start each group in
    # its own 1 KiB SDRAM row so a short page needs only one burst.
    start, end = 163840, 262144
    check(end <= len(payload) and not any(payload[start:end]) and
          all(op not in (1, 257) or a+n <= start or a >= end
              for op, a, _, n in commands), 'occupied parameter rows')
    def pages(dst):
        return [i for i, (op, _, d, _) in enumerate(commands) if op == 257 and d == dst]

    for i, j in zip(pages(BIAS), pages(DESC), strict=True):
        _, a, _, n = commands[i]
        _, b, _, size = commands[j]
        check(i < j and n % 32 == 0 and size == 24 and
              a+n <= len(payload) and b+size <= len(payload), 'parameter row shape')
        addr = start + (32-n) % 64
        desc = addr+n
        check(desc+size <= end, 'parameter row capacity')
        payload[addr:desc] = payload[a:a+n]
        payload[desc:desc+size] = payload[b:b+size]
        commands[i] = (257, addr, BIAS, n)
        commands[j] = (257, desc, DESC, size)
        start = (desc+size+1023) // 1024 * 1024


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
            stream_rgb(commands)
            inputs = rgb_rows(inputs)
        elif original:
            sparse_tiles(tiles, commands, payload, model)
            inputs = kws_rows(inputs)
            pc, = [j for j,(op,a,b,n) in enumerate(commands) if op==257 and b<0x8000]
            check(commands[pc] == (257,0,0,5120), 'KWS activation transfer')
            check(pc == 3 and [c[2] for c in commands[:3]] == [WEIGHT, BIAS, SHIFT], 'KWS parameter order')
            commands[:4] = [(257, 0, 0, len(inputs)), *commands[:3]]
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
        pack_coefficients(commands, payload)
        if original:
            group_parameters(commands, payload)
        check_streams(commands, tiles)
        code = b''.join(CMD.pack(*r) for r in commands) + bytes(16)
        row = finish(out, name, model, code, bytes(payload),
                     inputs, files['output.bin'], meta['score_scale'],
                     dict(meta['source'], phase=14, omitted_channels=dropped,
                          vww_weight_staging=model == 'vww' and original,
                          vww_rgb_reuse=model == 'vww', sparse64=original,
                          vww_depthwise_rows=model == 'vww'), fast=True)
        check(row['command_bytes'] <= 4096, 'program exceeds command memory')
        for key in files.keys() - {'commands.bin', 'payload.bin', 'input.bin'}:
            check(row['hashes'][key] == meta['hashes'][key], f'changed {name}/{key}')
        (out/name/'tiles.json').write_text(json.dumps(tiles, indent=2)+'\n')
        result.append(row)
    (out/'manifest.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    load_fixtures(out, fast=True)
    return result


if __name__ == '__main__':
    print('Compiled', len(prepare(Path(sys.argv[1]) if len(sys.argv)>1 else WORK)), 'programs')
