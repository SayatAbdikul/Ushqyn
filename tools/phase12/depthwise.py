"""Compile edge reuse for the early VWW depthwise stages."""
from tools.phase7.release import check

# Each row is an integral number of four-pixel blocks. Select two address
# bits such that the next column of three successive rows uses three banks.
# Keys are the producer indices. Values are width, OC4 groups and XOR code.
ROWS = {0: (48, 2, 3), 4: (48, 2, 3), 8: (24, 8, 5), 12: (12, 16, 5)}
# Stride-two consumers keep the Phase 11 one-bit bank permutation.
# Keys are consumer indices. Values use the same format as ROWS.
PAIRS = {3: (48, 4, 2), 7: (48, 4, 2), 11: (24, 8, 4)}


def row_schedule(i, tile, cfg, w, data, allocate):
    """Pair the producer layout with the depthwise reader and row weights."""
    if i in ROWS:
        width, groups, code = ROWS[i]
        check(cfg[0] == 0 and cfg[9] == width and cfg[5] == groups
              and not cfg[15] & 0x70 and tile['retained'], 'invalid VWW row producer')
        cfg[15] |= code << 4
    elif i + 1 in PAIRS:
        width, groups, code = PAIRS[i + 1]
        check(cfg[0] == 0 and cfg[9] == width and cfg[5] == groups
              and (cfg[15] >> 4) & 7 == code and tile['retained'], 'invalid VWW pair producer')
    elif i - 1 in ROWS or i in PAIRS:
        if i in PAIRS:
            width, groups, code = PAIRS[i]
            check(cfg[:4] == bytes([1, 2, 0, 0]) and cfg[4] == cfg[5] == groups
                  and cfg[7] == width and cfg[9] * 2 == width and cfg[15] == code << 1
                  and cfg[10:12] == bytes([9, 0]) and tile['retained'] and w[3] == groups * 40,
                  'invalid VWW depthwise pair')
        else:
            width, groups, code = ROWS[i - 1]
            check(cfg[:2] == bytes([1, 1]) and cfg[2] == (0 if i == 5 else 1)
                  and cfg[3] == 1 and cfg[4] == cfg[5] == groups and cfg[7] == cfg[9] == width
                  and cfg[10:12] == bytes([9, 0]) and cfg[15] == 0 and tile['retained']
                  and w[3] == groups * 40, 'invalid VWW depthwise row')
        # The existing four-beat KWS datapath needs three aligned 16-byte
        # weight rows. Each one contains three OC4 taps and one zero word.
        packed = b''.join(data[j+r:j+r+12] + bytes(4)
                          for j in range(w[1], w[1]+w[3], 40) for r in (0, 12, 24))
        cfg[15] = 0x80 | (code << 1)
        tile['weights'] = len(packed)
        w = (w[0], allocate(packed), w[2], len(packed))
    return w
