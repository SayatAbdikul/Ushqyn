"""Compile the Phase 10 programs for the Phase 11 memory schedule."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import load_fixtures
from tools.phase7.fixtures import CMD, finish
from tools.phase7.release import check, read
from tools.phase9.programs import RUN, WAIT, prepare as phase10
from tools.phase11.layout import HALO, ORDER, PITCH, compact, expand

WORK = ROOT/'work/phase11'
WEIGHT, BIAS, SHIFT, LUT, DESC = 0x8000, 0xa000, 0xa800, 0xb000, 0xc000

# Original tile number -> input and output byte offsets, input and output
# heights and first output row. The two VWW variants share this geometry.
# Split the 48-wide chain at output row 13 of the stride-2 operation.
# Keep stem rows 25..27 at 10368. Append 20 new rows at 11520. Only
# row 26 of the next two operations repeats. Assemble the 24-wide result
# at offset zero without external stores or reloads.
VWW = {
    0:  (4096,    768, 28, 28,  0),
    1:  (768,       0, 28, 27,  0),
    2:  (0,     12032, 27, 27,  0),
    3:  (12032,     0, 27, 13,  0),
    4:  (12544, 11520, 20, 20, 28),
    5:  (10368,  4992, 23, 22, 26),
    6:  (4992,  13440, 22, 22, 26),
    7:  (13440,  4992, 22, 11, 13),
    # The 24-wide chain fits in a single pass. Equal-size writes trail
    # their input by 2048 bytes for the depthwise and pointwise layers.
    16: (0,     14336, 24, 24,  0),
    17: (14336, 12288, 24, 24,  0),
    18: (12288, 10240, 24, 24,  0),
    19: (10240,     0, 24, 12,  0),
    24: (0,     23552, 12, 12,  0),
}


def place(index, tile, cfg):
    ia, oa, ih, oh, first = VWW[index]
    size_in, size_out = ih*cfg[7]*cfg[4]*4, oh*cfg[9]*cfg[5]*4
    if index in (0, 4):
        check(cfg[0] == 0 and cfg[4:6] == bytes([7, 2]) and cfg[7] == cfg[9] == 48
              and tile['k'] == 27 and cfg[15] == 0, 'VWW stem geometry')
        size_in = ih*PITCH+HALO
        cfg[4], cfg[10], cfg[15] = 5, 28, 0x80
        tile.update(k=28, input_ext=first*PITCH)
    check(not (ia | oa) & 15 and max(ia+size_in, oa+size_out) <= 32768,
          'activation range')
    if ia < oa+size_out and oa < ia+size_in:
        # For each four-pixel block, writes must end before the earliest
        # possible read of any later block. A stride-1 depthwise window
        # can look back one whole row plus the left neighbor. Round up
        # to a block to account for the four-bank layout.
        check(cfg[1] == 1 and cfg[7] == cfg[9] and cfg[7] % 4 == 0
              and cfg[0] in (0, 1) and cfg[5] <= cfg[4], 'unsafe in-place geometry')
        back = (cfg[7]+4)*cfg[4]*4 if cfg[0] == 1 else 0
        check(ia-oa >= max(back, cfg[4]*16), 'unsafe in-place update')
    cfg[6], cfg[8] = ih, oh
    cfg[13:15] = (ia//16).to_bytes(2, 'little')
    cfg[16:18] = (oa//16).to_bytes(2, 'little')
    tile.update(ia=ia, oa=oa, input=size_in, output=size_out, retained=True, first=first*cfg[9])
    tile.pop('strip_retained', None)
    if index in (3, 7):
        tile['strip_retained'] = True


def compile_program(code, data, tiles, model):
    """Rebuild the prefetch stream from the Phase 10 parameter pages."""
    rows = list(CMD.iter_unpack(code))
    src = {dst: [row for row in rows if row[0] == 257 and row[2] == dst]
           for dst in (WEIGHT, BIAS, SHIFT, LUT, DESC)}
    check(rows.count(RUN) == rows.count(WAIT) == len(tiles)
          and all(len(src[d]) == len(tiles) for d in (WEIGHT, BIAS, SHIFT, DESC)),
          'incomplete tile stream')
    vww = model == 'vww'
    check(len(tiles) == (45 if vww else 11), 'unexpected graph')
    payload = bytearray(data)
    # Reuse the unallocated space between the packed input and score slots.
    cursor = 65536
    check(all(a+n <= cursor or a >= 131072 for op, a, _, n in rows if op in (1, 257)),
          'occupied parameter space')

    def allocate(block, align=64, offset=0):
        nonlocal cursor
        start = cursor + (offset-cursor) % align
        cursor = start + len(block)
        check(cursor <= 131072 and not any(payload[start:cursor]), 'parameter overflow')
        payload[start:cursor] = block
        return start

    inputs = 0
    result, commands = [], []
    luts = iter(src[LUT])
    for i, tile in enumerate(tiles):
        cfg = bytearray.fromhex(tile['config'])
        lut = next(luts) if cfg[19] & 1 else None
        if vww and i <= 24:
            if i not in VWW:
                continue
            place(i, tile, cfg)
        w, b, s, desc = [src[d][i] for d in (WEIGHT, BIAS, SHIFT, DESC)]
        check((w[3], b[3], s[3], desc[3]) == (tile['weights'], cfg[5]*32, cfg[5]*8, 24)
              and data[desc[1]:desc[1]+24].hex() == tile['config'], 'invalid parameter page')
        k = tile['k']
        if vww and 'input_ext' in tile:
            check(w[3] == 112*cfg[5], 'stem weight pitch')
            # One 32-bit word per term holds the four output channels.
            packed = b''.join(data[j+4*t:j+4*t+4]
                              for j in range(w[1], w[1]+w[3], 112) for t in ORDER)
            payload[w[1]:w[1]+w[3]] = packed
        if not vww and tile['mode'] == 1:
            # Pad each of the three depthwise rows separately. Each OC4
            # group becomes three (left, center, right, zero) vectors.
            check(cfg[:4] == bytes([1, 1, 1, 1]) and cfg[6] == cfg[8]
                  and cfg[7] == cfg[9] == 5 and cfg[15] == 0 and k == 9
                  and w[3] == cfg[5]*40, 'KWS depthwise geometry')
            packed = b''.join(data[j+r:j+r+12]+bytes(4)
                              for j in range(w[1], w[1]+w[3], 40) for r in (0, 12, 24))
            cfg[15] |= 0x80
            tile['weights'] = len(packed)
            w = (257, allocate(packed, 1024), WEIGHT, len(packed))
        if tile['mode'] == 0 and k % 4 in (1, 2):
            # OC4 weights are packed in pairs of inputs. Append a zero
            # pair to match the activation pitch and allow four-wide issue.
            stride = ((k+1)//2)*8
            check(stride*cfg[5] == w[3] and cfg[4] == (k+3)//4, 'dense pitch')
            packed = b''.join(data[j:j+stride]+bytes(8)
                              for j in range(w[1], w[1]+w[3], stride))
            check(len(packed) <= 8192, 'weight page overflow')
            tile.update(k=cfg[4]*4, weights=len(packed))
            cfg[10:12] = tile['k'].to_bytes(2, 'little')
            w = (257, allocate(packed, 1024), WEIGHT, len(packed))
        if i and not lut and 'input_ext' not in tile:
            # Leave the descriptor in the last line of the shift prefetch.
            shifts = data[s[1]:s[1]+s[3]]
            addr = allocate(shifts+cfg, offset=32-len(shifts))
            s = (257, addr, SHIFT, len(shifts))
            desc = (257, addr+len(shifts), DESC, 24)
        else:
            payload[desc[1]:desc[1]+24] = cfg
        tile['config'] = cfg.hex()
        commands.extend([w, b, s])
        if i:
            commands.append(WAIT)
        if lut:
            commands.append(lut)
        if 'input_ext' in tile:
            check(tile['input_ext'] == inputs, 'input strip discontinuity')
            commands.append((257, inputs, tile['ia'], tile['input']))
            inputs += tile['input'] - (HALO if vww else 0)
        commands.extend([desc, RUN])
        result.append(tile)
    check(next(luts, None) is None and inputs == (48*PITCH if vww else 5120), 'input coverage')
    check(rows[-1] == (1, 131072, result[-1]['oa'], 2 if vww else 12), 'score store')
    commands.extend([WAIT, rows[-1], (0, 0, 0, 0)])
    return b''.join(CMD.pack(*row) for row in commands), bytes(payload), result


def prepare(base):
    phase10(base/'baseline')
    src, out = base/'baseline/programs', base/'programs'
    result = []
    for f in load_fixtures(src, fast=True):
        meta, files = f.row, f.files
        name = meta['name']
        # finish regenerates the six commands from the score checkpoint on.
        code, data, tiles = compile_program(files['commands.bin'][:-96],
            files['payload.bin'][:meta['table_ext']], read(src/name/'tiles.json'), meta['model'])
        inputs = files['input.bin']
        if meta['model'] == 'vww':
            inputs = compact(inputs)
            check(expand(inputs) == files['input.bin'], f'changed {name} stem input')
        row = finish(out, name, meta['model'], code, data,
                     inputs, files['output.bin'], meta['score_scale'],
                     dict(meta['source'], phase=11, cached_descriptors=True,
                          kws_depthwise_rows=meta['model'] == 'kws',
                          vww_two_strips=meta['model'] == 'vww',
                          vww_shared_rows=meta['model'] == 'vww'), fast=True)
        for key in ('output.bin', 'checks.txt', 'probabilities.bin'):
            check(row['hashes'][key] == meta['hashes'][key], f'changed {name}/{key}')
        (out/name/'tiles.json').write_text(json.dumps(tiles, indent=2)+'\n')
        result.append(row)
    (out/'manifest.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    load_fixtures(out, fast=True)
    return result


if __name__ == '__main__':
    print('Compiled', len(prepare(WORK)), 'programs')
