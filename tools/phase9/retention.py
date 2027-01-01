"""Retain consecutive output strips across groups of tiles in activation RAM."""
from itertools import groupby

from tools.phase7.fixtures import CMD
from tools.phase7.release import check

CAPACITY = 32768


def reuse_windows(rows, tiles, inputs, occupied):
    """Keep a prefix of the next packed input if its old bytes are still live."""
    for (prev, old_pc), (i, pc) in zip(inputs, inputs[1:]):
        _, addr, _, size = rows[pc]
        old_addr = tiles[prev]['input_ext']
        offset = addr - old_addr
        base = tiles[prev]['ia'] + offset
        keep = min(size, tiles[prev]['input'] - offset)
        out, end = occupied[i][1]
        if (offset < 0 or keep <= 0 or base+size > CAPACITY
                or (base < end and base+size > out)):
            continue
        # Include the previous tile's output and all intervening live ranges.
        # Stop at the first overwritten byte, even for partial overlaps.
        for j in range(prev, i):
            for a, b in occupied[j][1 if j == prev else 0:]:
                if b > base:
                    keep = min(keep, a-base)
        if keep <= 0:
            continue
        check(all(op != 1 or a+n <= addr or a >= addr+keep
                  for op, a, _, n in rows[old_pc+1:pc]), 'input overwritten in SDRAM')
        for j in range(prev+1, i):
            occupied[j].append((base, base+keep))
        occupied[i][0] = (base, base+size)
        tiles[i].update(ia=base, reused_input_bytes=keep)
        rows[pc] = (257, addr+keep, base+keep, size-keep) if size > keep else None


def placement(stores, loads, occupied):
    """Find the longest suffix that fits. Intervals are half-open, in bytes.

    Each strip keeps its position relative to the external tensor. A reload
    that overlaps the suffix only transfers its missing prefix. Reserve the
    prefix too, but only during that consumer's tile.
    """
    for start, (_, _, lo, _) in enumerate(stores):
        end = stores[-1][3]
        live = []
        for i, _, a, b in stores[start:]:
            readers = [j for j, _, x, y in loads if x < b and y > a]
            check(readers and min(readers) > i, 'invalid strip lifetime')
            live.append((i, max(readers), a, b))
        for i, _, a, b in loads:
            if a < lo < b:
                live.append((i, i, a, lo))
        # First fit. Skip directly past a conflicting live interval.
        base = lo - min(a for _, _, a, _ in live)
        while base + end - lo <= CAPACITY:
            advance = base
            for first, last, x, y in live:
                for t in range(first, last+1):
                    for a, b in occupied[t]:
                        if base+x-lo < b and base+y-lo > a:
                            advance = max(advance, b+lo-x)
            if advance == base:
                return start, base-lo, live
            base = (advance+15) & ~15
    return None


def retain(code, tiles):
    """Match complete producer stores with subsequent strip loads.

    Phase 8 uses one store per non-retained tile and a separate address
    range per group of strips. Leave classifier stores unchanged.
    """
    rows = list(CMD.iter_unpack(code))
    occupied = [[(t['ia'], t['ia']+t['input']), (t['oa'], t['oa']+t['output'])]
                for t in tiles]
    stores, loads, inputs = [], [], []
    i = 0
    for pc, (op, a, b, n) in enumerate(rows):
        if op == 2:
            i += 1
        elif op == 1 and i < len(tiles):
            t = tiles[i-1]
            check(i and not t['retained'] and b == t['oa'] and n == t['output']
                  and (a | b | n) % 16 == 0, 'expected full strip store')
            stores.append((i-1, pc, a, a+n))
        elif op == 257 and b < CAPACITY:
            t = tiles[i]
            check(b == t['ia'] and n == t['input'] and (a | b | n) % 16 == 0,
                  'expected full strip load')
            if t['layer'] == 1:
                t['input_ext'] = a
                inputs.append((i, pc))
            else:
                loads.append((i, pc, a, a+n))
    check(i == len(tiles), 'tile count')
    reuse_windows(rows, tiles, inputs, occupied)
    matched = set()
    for _, group in groupby(stores, key=lambda s: tiles[s[0]]['layer']):
        parts = list(group)
        lo, hi = parts[0][2], parts[-1][3]
        check(all(x[3] == y[2] for x, y in zip(parts, parts[1:])), 'noncontiguous strips')
        readers = [r for r in loads if lo <= r[2] and r[3] <= hi]
        check(not matched.intersection(readers), 'ambiguous spill region')
        matched.update(readers)
        plan = placement(parts, readers, occupied)
        if plan is None:
            continue
        start, delta, live = plan
        boundary = parts[start][2]
        for first, last, a, b in live:
            for j in range(first, last+1):
                occupied[j].append((a+delta, b+delta))
        for j, pc, a, _ in parts[start:]:
            tiles[j].update(oa=a+delta, retained=True, strip_retained=True)
            rows[pc] = None
        for j, pc, a, b in readers:
            if b > boundary:
                tiles[j]['ia'] = a+delta
                rows[pc] = (257, a, a+delta, boundary-a) if a < boundary else None
    check(matched == set(loads), 'unmatched strip reload')
    return b''.join(CMD.pack(*row) for row in rows if row is not None)
