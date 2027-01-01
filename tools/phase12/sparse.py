"""Compile exact two-pixel KWS pointwise kernels for the 64 multipliers."""
from struct import pack_into, unpack_from

from tools.phase7.release import check


def repack(weights, coefficients):
    """Rebase -128 to 0. Write four interleaved eight-output weight vectors."""
    check(len(weights) == 4096 and len(coefficients) == 512, 'sparse page length')
    coeff = bytearray(coefficients)
    result = bytearray(4096)
    bound = 0
    for oc in range(64):
        terms = []
        for ic in range(64):
            val = weights[256*(oc//4) + 4*ic + oc % 4]
            # One memory row per (input group, output group). The input
            # channel modulo four selects the 64-bit bank at that row.
            result[256*(ic//4) + 32*(oc//8) + 8*(ic % 4) + oc % 8] = val
            terms.append(val if val < 128 else val-256)
        bound = max(bound, 255*sum(map(abs, terms)))
        bias = unpack_from('<i', coeff, 8*oc)[0] - 128*sum(terms)
        check(-(1 << 31) <= bias < 1 << 31, 'sparse bias overflow')
        pack_into('<i', coeff, 8*oc, bias)
    check(bound < 1 << 20, 'sparse accumulator overflow')
    return bytes(result), bytes(coeff), bound


def sparse_pointwise(tiles, commands, payload):
    """Apply only to the full 25x5, 64-to-64 original KWS pointwise tiles."""
    def pages(dst):
        return [(a, n) for op, a, d, n in commands if op == 257 and d == dst]
    weights, biases, desc = map(pages, (0x8000, 0xa000, 0xc000))
    for i, (tile, (wa, wn), (ba, bn), (da, dn)) in enumerate(
            zip(tiles, weights, biases, desc, strict=True)):
        if tile['mode'] or tile['k'] != 64 or tile['weights'] != 4096:
            continue
        cfg = bytearray.fromhex(tile['config'])
        check(cfg[:16] == bytes.fromhex('00010000101019051905400080000000')
              and cfg[19] == 0 and dn == 24 and payload[da:da+dn] == cfg
              and int.from_bytes(cfg[16:18], 'little') == 1536
              and tile['input'] == tile['output'] == 8192, 'sparse KWS descriptor')
        w, b, bound = repack(payload[wa:wa+wn], payload[ba:ba+bn])
        # Reorder the preceding depthwise writes in 32-pixel blocks.
        # Both layers use disjoint buffers. The sparse writes restore the
        # original layout before any downstream layer reads this tensor.
        prev = tiles[i-1]
        pa, pn = desc[i-1]
        old = bytearray.fromhex(prev['config'])
        check(i > 0 and prev['mode'] == 1 and prev['input'] == prev['output'] == 8192
              and prev['ia'] == tile['oa'] == 24576 and prev['oa'] == tile['ia'] == 0
              and old[4:10] == cfg[4:10] and old[19] == 0 and pn == 24
              and payload[pa:pa+pn] == old, 'vertical KWS descriptor')
        old[19] |= 0x40
        payload[pa:pa+pn] = old
        prev.update(config=old.hex(), vertical=True)
        cfg[19] |= 0xc0
        payload[wa:wa+wn] = w
        payload[ba:ba+bn] = b
        payload[da:da+dn] = cfg
        tile.update(config=cfg.hex(), bound=bound, sparse=True, vertical=True)


def vertical_position(p):
    """Physical position for a logical pixel before a vertical sparse pass."""
    i = p % 32
    return p if i >= 30 else p-i%10 + 2*(i%5) + int(i%10 >= 5)


def sparse_beats(writes, vertical=False):
    """Predict the exact number of issued beats from the dense predecessor."""
    check(len(writes) == 8192, 'sparse input size')
    if vertical:
        packed = bytearray(8192)
        for i in range(128):
            q = vertical_position(i)
            for g in range(16):
                src = (i//4)*256 + g*16 + (i%4)*4
                dst = (q//4)*256 + g*16 + (q%4)*4
                packed[dst:dst+4] = writes[src:src+4]
        writes = packed
    beats = 0
    for p in range(0, 128, 2):
        counts = [0]*4
        for group in range(16):
            base = (p//4)*256 + 16*group + (p % 4)*4
            for lane in range(4):
                if ((p < 125 and writes[base+lane] != 128) or
                        (p+1 < 125 and writes[base+4+lane] != 128)):
                    counts[lane] += 1
        beats += 8*max(4, *counts)
    return beats
