"""Schedule the upstream VWW model for the unmodified Phase 14 engine.

All indices in the transformations refer to the 33 input tiles. A RUN flips
the parameter bank even when the two operations belong to the same layer.
"""
from copy import deepcopy
from dataclasses import dataclass
import struct

import numpy as np

from tools.phase12.programs import geometry
from tools.phase14.programs import BIAS, DESC, WEIGHT, check

RUN = (2, 0, 0x80000000, 0)
WAIT = (259, 0, 0, 0)
TABLE = 31744
STRIPS = {0: (0, 4096, 16704), 4: (16128, 12544, 12096)}


@dataclass
class _Tile:
    row: dict
    cfg: bytearray
    weights: bytes
    bias: bytes

    def place(self, ia, oa, *, heights=None, top=None, first=0):
        check(0 <= ia < WEIGHT and 0 <= oa < WEIGHT and ia % 16 == oa % 16 == 0,
              'invalid VWW activation address')
        c = self.cfg
        c[13:15] = (ia // 16).to_bytes(2, 'little')
        c[16:18] = (oa // 16).to_bytes(2, 'little')
        self.row.update(ia=ia, oa=oa, first=first)
        if heights:
            c[6], c[8] = heights
            if top is not None:
                c[2] = top
            c[20:] = geometry(c)
            self.row.update(input=c[6]*c[7]*c[4]*4, output=c[8]*c[9]*c[5]*4)


def _decode(commands, payload, tiles):
    check(len(tiles) == 33 and len(commands) == 174, 'unexpected VWW program size')
    plan = []
    pc = 0
    for i, row in enumerate(tiles):
        c = bytearray.fromhex(row['config'])
        check(len(c) == 24 and c[0] == row['mode'] and int.from_bytes(c[10:12], 'little') == row['k'] and
              int.from_bytes(c[13:15], 'little')*16 == row['ia'] and
              int.from_bytes(c[16:18], 'little')*16 == row['oa'], 'VWW tile metadata')
        slots = (c[8]*c[9]+3)//4
        shape = (2*slots-1).to_bytes(4, 'little') if c[19] & 128 else geometry(c)
        size_in = STRIPS[i][2] if i in STRIPS else ((c[6]*c[7]+3)//4)*16*c[4]
        check(c[20:] == shape and row['input'] == size_in and row['output'] == slots*16*c[5] and
              row['retained'] == (i < 32), 'unexpected VWW tile shape')
        if i >= 9:
            producer = plan[-1]
            check(producer.row['oa'] == row['ia'] and producer.row['output'] == row['input']
                  and producer.cfg[8:10] == c[6:8] and producer.cfg[5] == c[4] and
                  (producer.cfg[15] >> 4) & 7 == (c[15] >> 1) & 7, 'broken VWW tile dependency')
        pages = []
        for target, size in ((WEIGHT, row.get('weight_dma', row['weights'])),
                             (BIAS, c[5]*32), (DESC, 24)):
            if target == DESC and i:
                check(commands[pc] == WAIT, 'VWW parameter order')
                pc += 1
            op, src, dst, n = commands[pc]
            check(op == 257 and dst == target and n == size and src % 8 == 0 and
                  28224 <= src < src+n <= len(payload)-1024 and (src+n <= 131072 or src >= 131074),
                  'VWW parameter page')
            pages.append(bytes(payload[src:src+n]))
            pc += 1
        check(c == pages[2], 'stale VWW descriptor')
        if i in STRIPS:
            check(commands[pc] == (257, *STRIPS[i]) and
                  (row['input_ext'], row['ia'], row['input']) == STRIPS[i], 'VWW RGB dependency')
            pc += 1
        check(commands[pc] == RUN, 'missing VWW RUN')
        pc += 1
        plan.append(_Tile(dict(row, phase14_tile=i), c, pages[0], pages[1]))
    check(commands[pc:pc+2] == [WAIT, (1, 131072, 32752, 2)] and
          commands[-5] == (257, len(payload)-1024, 0, 1024) and len(payload)-1024 >= 0x31000 and
          commands[-4] == (517, 32752, 0, 1024), 'unexpected VWW score or table address')
    return plan


def _fold(plan):
    """Eliminate tile 25's constant channel 12 and three unused channels."""
    point, dw, next_point = plan[24:27]
    check(point.cfg[:12] == bytes([0,1,0,0,5,5,6,6,6,6,19,0]) and
          dw.cfg[:12] == bytes([1,1,1,1,5,5,6,6,6,6,9,0]) and
          next_point.cfg[:12] == bytes([0,1,0,0,5,7,6,6,6,6,20,0]) and
          dw.cfg[15] == point.cfg[15] == 0 and dw.cfg[18:20] == bytes([128, 0]) and
          point.cfg[19] == next_point.cfg[19] == 0, 'unsupported constant fold')
    # Bound the corrected sum and both rounded endpoints over the entire
    # signed byte domain. The nonnegative multiplier preserves order.
    w = np.frombuffer(dw.weights, np.int8).reshape(5,10,4)[3,:9,0].astype(np.int64)
    q, = struct.unpack_from('<Q', dw.bias, 12*8)
    bias = q & 0x7ffffff
    multiplier = (q >> 32) & 0x7fffffff
    shift = ((q >> 27) & 31) | ((q >> 63) << 5)
    lo = bias + int(np.minimum(-128*w, 127*w).sum())
    hi = bias + int(np.maximum(-128*w, 127*w).sum())
    check(bias < 2**25 and shift > 0 and lo >= 0 and
          all((s*multiplier + (1 << (shift-1))) >> shift == 6 for s in (lo, hi)),
          'VWW channel 12 is not provably constant')
    constant = 6 - 128
    keep = [i for i in range(17) if i != 12]
    for tile in (point, dw):
        matrix = np.frombuffer(tile.weights, np.int8).reshape(5,-1,4).transpose(1,0,2).reshape(-1,20)
        tile.weights = matrix[:,keep].reshape(-1,4,4).transpose(1,0,2).tobytes()
        tile.bias = np.frombuffer(tile.bias, '<u8')[keep].tobytes()
        tile.cfg[5] = 4
        tile.row.update(weights=len(tile.weights), output=36*16)
    dw.cfg[4] = next_point.cfg[4] = 4
    dw.row['input'] = next_point.row['input'] = 36*16
    dw.cfg[20:] = geometry(dw.cfg)
    weights = np.frombuffer(next_point.weights, np.int8).reshape(7,20,4)
    check(not weights[:,17:,:].any(), 'nonzero VWW padding weights')
    b = np.frombuffer(next_point.bias, '<u4').reshape(-1,2).copy()
    check(not np.any(b[:,0] & (1 << 26)), 'escaped VWW bias')
    old = ((b[:,0] & 0x3ffffff).astype(np.int64) + 2**25) % 2**26 - 2**25
    new = old + constant*weights[:,12,:].astype(np.int64).ravel()
    reduced = weights[:,keep,:].astype(np.int64)
    bound = int((128*np.abs(reduced).sum(1)).max())
    check(bound < 2**20 and np.abs(new).max() < 2**25, 'VWW fold arithmetic range')
    b[:,0] = (b[:,0] & 0xfc000000) | (new & 0x3ffffff).astype(np.uint32)
    next_point.weights = reduced.astype(np.int8).tobytes()
    next_point.bias = b.tobytes()
    next_point.cfg[10] = 16
    next_point.row.update(k=16, weights=len(next_point.weights), bound=bound)
    # Spread reads over the four activation banks for the stride-two consumer.
    next_point.cfg[15] = (next_point.cfg[15] & 0x8f) | (5 << 4)
    plan[27].cfg[15] = (plan[27].cfg[15] & 0xf1) | (5 << 1)
    return dict(channel=12, value=constant, corrected_sum=[lo, hi], omitted=4)


def _skip_rows(plan):
    """A zero multiplier yields -128, which never enters the sparse queue."""
    for i, count in ((18, 2), (20, 3)):
        prev, tile = plan[i-1:i+1]
        check(prev.cfg[0] == 1 and prev.cfg[18:20] == bytes([128, 0]) and
              prev.cfg[5] == tile.cfg[4] and tile.cfg[19] == 128 and tile.cfg[12] == 128 and
              prev.row['oa'] == tile.row['ia'] and len(tile.weights) == tile.cfg[4]*4*64 and
              all(((q >> 32) & 0x7fffffff) == 0 for q, in struct.iter_unpack('<Q', prev.bias[-count*8:])) and
              not any(tile.weights[-64*count:]), 'unproven inactive VWW row')
        tile.weights = tile.weights[:-64*count]
        tile.row['inactive_weight_rows'] = count


def _split(dw):
    """Run four rows followed by two rows, with one input halo on each side."""
    c = dw.cfg
    check(c[:4] == bytes([1,1,1,1]) and c[6:12] == bytes([6,6,6,6,9,0]) and
          c[4] == c[5] and c[15] == 0 and dw.row['oa'] == 0, 'unsupported VWW depthwise split')
    channels = 4*c[4]
    ia = dw.row['ia']
    last = deepcopy(dw)
    dw.place(ia, 0, heights=(5, 4))
    # The last three source rows start at pixel 18. SRAM addresses name
    # quartets. Point at pixel 16 and set the first origin to slot 1
    # (pixel 18 minus one column of left padding). Keep all pitch terms.
    last.place(ia + 16*channels, 24*channels, heights=(3, 2), top=0, first=24)
    g = int.from_bytes(last.cfg[20:], 'little')
    last.cfg[20:] = ((g & ~(511 << 11)) | (1 << 18)).to_bytes(4, 'little')
    last.row.update(input_pixel_offset=2, input=20*channels)
    return last


def _stage(plan):
    """Place sparse weight suffixes in unused portions of earlier pages."""
    # Slots alternate. The second part of each depthwise operation flips
    # the page again so the next pointwise operation can reuse its tail.
    later = {i: _split(plan[i]) for i in (17, 19)}
    for earlier, dw, consumer in ((15, 17, 18), (19, 19, 20)):
        stage, target = plan[earlier], plan[consumer]
        prefix = len(plan[dw].weights)
        check(len(stage.weights) <= prefix < len(target.weights), 'VWW staging overlap')
        stage.weights = stage.weights.ljust(prefix, b'\0') + target.weights[prefix:]
        target.weights = target.weights[:prefix]
    # The last dense tile needs 896 bytes. Move the last 256 and
    # middle 192 bytes to the same bank during tiles 21 and 23.
    tail = plan[28].weights
    a, b = len(plan[26].weights), len(plan[22].weights)
    check(len(plan[24].weights) <= a < b < len(tail), 'VWW dense staging overlap')
    plan[22].weights += tail[b:]
    plan[24].weights = plan[24].weights.ljust(a, b'\0') + tail[a:b]
    plan[28].weights = tail[:a]
    return later


def _layout(plan, repeated, extra):
    """Arrange the two RGB strips and keep shared rows live between them."""
    # These two layouts require the upstream row widths, padding, bank
    # permutations and strides. The two strips share all four kernels.
    shapes = (
        (0,1,0,0,3,2,28,48,28,48,28,0xb0),
        (1,1,1,1,2,2,28,48,27,48,9,0x86),
        (0,1,0,0,2,4,27,48,27,48,8,0x20),
        (1,2,0,0,4,4,27,48,13,24,9,0x84),
        (0,1,0,0,3,2,20,48,20,48,28,0xb0),
        (1,1,0,1,2,2,23,48,22,48,9,0x86),
        (0,1,0,0,2,4,22,48,22,48,8,0x20),
        (1,2,0,0,4,4,22,48,11,24,9,0x84),
        (0,1,0,0,4,8,24,24,24,24,16,0x50),
    )
    for tile, shape in zip(plan[:9], shapes):
        c = tile.cfg
        check((*c[:11], c[15]) == shape and c[11:13] == bytes([0, 128]) and
              c[18:20] == bytes([128, 0]), 'unsupported RGB strip geometry')
    for i in range(4):
        a, b = plan[i], plan[i+4]
        check(a.weights == b.weights and a.bias == b.bias, 'inconsistent VWW strip parameters')
    if repeated:
        # Leave the top 1024 bytes free. Tile 2 doubles the channel count
        # behind its source and preserves [9600,10752) for tile 5.
        plan[0].place(4096, 0)
        plan[1].place(0, 21376)
        plan[2].place(21376, 10752)
        plan[3].place(10752, 0)
        plan[4].place(12544, 10752, first=1344)
        plan[5].place(9600, 4992, first=1248)
        for i in (8,9,10,12,14,16,18,20,22,24,26,28,32):
            row = plan[i].row
            oa = row['oa'] - 1024
            plan[i].place(row['ia'], oa)
            if i < 32:
                plan[i+1].place(oa, plan[i+1].row['oa'])
        check(plan[5].row['oa'] == 4992 and plan[6].row['ia'] == 4992 and
              plan[6].row['oa'] == plan[7].row['ia'] == 13440 and plan[7].row['oa'] == 4992 and
              plan[8].row['ia'] == 0 and plan[8].row['oa'] == 13312, 'VWW retained RGB layout')
        return

    # Lower strip first. The first row of tile 2 at [2048,2816) and
    # the 13 rows of tile 3 at [2816,7808) must survive tiles 4 to 6.
    # Tile 4 wraps at 32 KiB to end at 768. Tile 6 ends exactly at 2048,
    # joining the retained row into the input of tile 7.
    plan[0].place(4096, 768, first=20*48)
    plan[0].row['input_ext'] = 20*576
    plan[1].place(1152, 12288, heights=(27,26), top=0, first=22*48)
    plan[2].place(12288, 2048, heights=(26,26), first=22*48)
    plan[3].place(2048, 2816, heights=(26,13), first=11*24)
    plan[4].place(12544, 25856)
    plan[4].row['input_ext'] = 0
    plan[5].place(25856, 7808, heights=(23,22), top=1)
    plan[6].place(7808, 17920)
    plan[7].place(17920, 7808, heights=(23,11))
    # Restore the output order in two launches without copying activations.
    plan[8].place(7808, 14336, heights=(11,11))
    extra[8] = deepcopy(plan[8])
    extra[8].place(2816, 22784, heights=(13,13), first=11*24)
    check(plan[9].row['ia'] == plan[8].row['oa'], 'VWW strip join address')


def _verify(plan, required, repeated):
    """Replay both parameter banks and check live SRAM extents before emission."""
    banks = [bytearray(8192), bytearray(8192)]
    check(len(plan) == (35 if repeated else 36), 'VWW bank parity')
    for i, tile in enumerate(plan):
        row = tile.row
        original = row['phase14_tile']
        bank = banks[i % 2]
        bank[:len(tile.weights)] = tile.weights
        expected = required[original]
        check(bank[:len(expected)] == expected, 'lost staged VWW weights')
        for start, size, circular in (('ia', 'input', (5, 7)), ('oa', 'output', (4, 6))):
            end = row[start] + row[size]
            if not repeated and original in circular:
                check(end - WEIGHT == {4: 768, 5: 1920, 6: 2048, 7: 2816}[original],
                      'unsafe VWW circular activation')
            else:
                check(end <= (TABLE if repeated else WEIGHT), 'unsafe VWW activation extent')


def _emit(plan, payload, tail, repeated):
    # All parameters have been decoded. Repack in disjoint SDRAM rows
    # above the input and away from the score, prefetch and Softmax slots.
    code = []
    addr = 0x8000
    for i, tile in enumerate(plan):
        row, cfg = tile.row, tile.cfg
        n = len(tile.weights)
        check(0 < n <= 8192 and n % 8 == 0 and addr+n <= 0x20000, 'VWW weight capacity')
        payload[addr:addr+n] = tile.weights
        code.append((257, addr, WEIGHT, n))
        addr += ((n+1023)//1024)*1024
        size = len(tile.bias)
        # Keep the descriptor inside the final 64-byte coefficient line.
        src = 0x28000 + i*1024 + (32-size) % 64
        check(size == cfg[5]*32 and src+size+24 <= 0x28000+(i+1)*1024 <= 0x31000 and
              (src+size) % 64 == 32, 'VWW coefficient capacity')
        payload[src:src+size+24] = tile.bias + cfg
        code.append((257, src, BIAS, size))
        if i:
            code.append(WAIT)
        code.append((257, src+size, DESC, 24))
        if i in STRIPS:
            code.append((257, row['input_ext'], row['ia'], row['input']))
        code.append(RUN)
        row.update(weight_dma=n, config=cfg.hex())
    if repeated:
        tail[1] = (1, 131072, TABLE-16, 2)
        tail[4] = (517, TABLE-16, 0, 1024)
    return code + tail


def optimize(commands, payload, tiles, *, repeated):
    """Lower a complete upstream Phase 14 program before common tail rewrites."""
    plan = _decode(commands, payload, tiles)
    fold = _fold(plan)
    _skip_rows(plan)
    extra = {}
    _layout(plan, repeated, extra)
    required = [tile.weights for tile in plan]
    # Phase 14 already placed the tail of tile 16 in tile 14's page.
    check(len(required[14]) == 7680 and len(required[16]) == 4096, 'VWW tile 16 staging')
    required[16] += required[14][4096:]
    extra.update(_stage(plan))
    ordered = []
    for i, tile in enumerate(plan):
        ordered.append(tile)
        if i in extra:
            ordered.append(extra[i])
    _verify(ordered, required, repeated)
    data = bytearray(payload)
    code = _emit(ordered, data, commands[-8:], repeated)
    commands[:] = code
    payload[:] = data
    tiles[:] = [tile.row for tile in ordered]
    return dict(fold=fold, reverse_strips=not repeated, split_tiles=sorted(extra),
                skipped_weight_bytes=320, table_sram=TABLE if repeated else 0)
