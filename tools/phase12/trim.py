"""Fold a provably constant suffix of a pointwise → pool → classifier chain."""

import numpy as np

from tools.phase7.release import check
from tools.phase11.programs import BIAS, DESC, SHIFT, WEIGHT


def fold_constants(tiles, commands, payload):
    """Shorten complete groups of four. Leave input-dependent channels intact.

    The pointwise operation must have zero weights, nonpositive corrected
    bias, nonnegative multiplier and a -128 output zero point on every removed
    channel. Saturation then gives -128 for every input. The global average
    has a zero corrected sum for each of these channels. It also emits -128.
    """
    point, pool, head = tiles[-3:]
    a, b, c = (bytearray.fromhex(t['config']) for t in (point, pool, head))
    groups, pixels = a[5], a[8]*a[9]
    check((a[0], b[0], c[0]) == (0, 2, 0) and (a[19], b[19], c[19]) == (0, 0, 2)
          and a[15] == c[15] == 0 and b[15] == 1 and c[5] == 1
          and a[18] == b[12] == b[18] == c[12] == 128
          and b[4] == b[5] == c[4] == groups and groups and pixels
          and a[6:8] == a[8:10] == b[6:8] and b[8:10] == c[6:8] == c[8:10] == b'\1\1'
          and int.from_bytes(b[10:12], 'little') == pool['k'] == pixels
          and int.from_bytes(c[10:12], 'little') == head['k'] == 4*groups
          and point['retained'] and pool['retained']
          and point['oa'] == pool['ia'] and pool['oa'] == head['ia']
          and point['output'] == pool['input'] == ((pixels+3)//4)*groups*16
          and pool['output'] == head['input'] == groups*16, 'unsupported classifier tail')

    pages = {}
    for dst in (WEIGHT, BIAS, SHIFT, DESC):
        pcs = [i for i, (op, _, d, _) in enumerate(commands) if op == 257 and d == dst]
        check(len(pcs) == len(tiles), 'incomplete parameters')
        pages[dst] = pcs[-3:]

    def page(i, dst, size):
        _, addr, _, n = commands[pages[dst][i]]
        check(n == size and addr+n <= len(payload), 'invalid classifier parameter size')
        return payload[addr:addr+n]

    for i, (tile, cfg) in enumerate(zip((point, pool, head), (a, b, c))):
        check(page(i, DESC, 24) == cfg, 'stale classifier descriptor')
        check(tile['weights'] == commands[pages[WEIGHT][i]][3], 'invalid weight size')
        page(i, SHIFT, cfg[5]*8)

    stride = 4*(point['k']+point['k']%2)
    w = np.frombuffer(page(0, WEIGHT, groups*stride), np.int8).reshape(groups, stride)
    q = np.frombuffer(page(0, BIAS, groups*32), '<i4').reshape(groups, 4, 2)
    constant = (w == 0).all(1) & (q[:, :, 0] <= 0).all(1) & (q[:, :, 1] >= 0).all(1)
    kept = groups
    while kept > 1 and constant[kept-1]:
        kept -= 1
    if kept == groups:
        return 0

    pool_q = np.frombuffer(page(1, BIAS, groups*32), '<i4').reshape(groups, 4, 2)
    check(page(1, WEIGHT, 8) == bytes([1])*8
          and (pool_q[kept:, :, 0] == 128*pixels).all()
          and (pool_q[kept:, :, 1] >= 0).all(), 'non-constant average pool')
    # The head stores one signed weight per input and output lane. A removed
    # input contributes -128*w to the corrected bias. Calculate in 64 bits.
    head_w = np.frombuffer(page(2, WEIGHT, groups*16), np.int8).astype(np.int64).reshape(-1, 4)
    head_q = np.frombuffer(page(2, BIAS, 32), '<i4').astype(np.int64).reshape(4, 2)
    head_q[:, 0] -= 128*head_w[4*kept:].sum(0)
    bound = 128*np.abs(head_w[:4*kept]).sum(0)
    check(bound.max() < 2**20 and (bound+np.abs(head_q[:, 0])).max() < 2**31,
          'classifier arithmetic range')

    def replace(i, dst, block, *, tail=False):
        pc = pages[dst][i]
        op, addr, _, n = commands[pc]
        check(0 < len(block) <= n and not len(block) % 8, 'invalid replacement page')
        # The descriptor stays at its old address in the last shift cache line.
        if tail:
            addr += n-len(block)
        if block != payload[addr:addr+len(block)]:
            check(all(j == pc or op2 != 257 or start+count <= addr or start >= addr+len(block)
                      for j, (op2, start, _, count) in enumerate(commands)),
                  'shared classifier page')
            payload[addr:addr+len(block)] = block
        commands[pc] = (op, addr, dst, len(block))

    dropped = 4*(groups-kept)
    a[5] = b[4] = b[5] = c[4] = kept
    c[10:12] = (4*kept).to_bytes(2, 'little')
    for i in (0, 1):
        replace(i, BIAS, page(i, BIAS, groups*32)[:kept*32])
        replace(i, SHIFT, page(i, SHIFT, groups*8)[:kept*8], tail=True)
    replace(0, WEIGHT, w[:kept].tobytes())
    replace(2, WEIGHT, head_w[:4*kept].astype(np.int8).tobytes())
    replace(2, BIAS, head_q.astype('<i4').tobytes())
    point.update(weights=kept*stride, output=point['output']//groups*kept,
                 omitted_channels=dropped)
    pool.update(input=point['output'], output=kept*16, omitted_channels=dropped)
    head.update(input=pool['output'], k=kept*4, weights=kept*16, bound=int(bound.max()))
    for i, (tile, cfg) in enumerate(zip((point, pool, head), (a, b, c))):
        replace(i, DESC, cfg)
        tile['config'] = cfg.hex()
    return dropped
