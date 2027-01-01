"""Pack four VWW windows into two vectors per source row."""
import numpy as np

from tools.phase11 import layout as phase11
from tools.phase7.release import check

# Logical terms are channel-major, then row-major in the 3x3 kernel.
# Issue two groups of four terms from each source row. Save the three
# rightmost blue terms for a seventh group with the zero-weight pad.
ORDER = tuple(j + 3*y for y in range(3) for j in (0, 9, 18, 1, 10, 19, 2, 11)) + (20, 23, 26, 27)
PITCH = 12*4*16
HALO = PITCH-2*16


def compact(packed):
    """Convert a Phase 11 VWW input. Reject inconsistent repeated bytes."""
    old = phase11.expand(packed)
    x = np.frombuffer(old, np.uint8).reshape(48, 12, 7, 4, 4)
    pixels = x.transpose(0, 1, 3, 2, 4).reshape(48, 12, 4, 28)
    blocks = pixels[..., ORDER].reshape(48, 12, 4, 7, 4).transpose(0, 1, 3, 2, 4)
    # Each window's right RGB is the next window's left RGB, except
    # at lane three. Use lane zero's duplicate right red to store that
    # final blue byte. The other right red/green pairs stay in place.
    saved = blocks[:, :, :4].copy()
    saved[:, :, 1::2, 0, 2] = blocks[:, :, 6, 3, :2]
    result = saved.tobytes() + bytes([128])*HALO
    check(expand(result) == packed, 'inconsistent VWW window overlap or padding')
    return result


def expand(data):
    """Reconstruct the Phase 11 stream at the same addresses as the RTL."""
    check(len(data) == 48*PITCH+HALO, 'invalid VWW RGB size')
    check(data[-HALO:] == bytes([128])*HALO, 'invalid VWW RGB bottom padding')
    words = np.frombuffer(data, np.uint8).reshape(-1, 4, 4)
    base = np.arange(48*12)[:, None]*4
    rows = words[base + (0, 1, 2, 3, 48, 49)]
    blue = np.full((48*12, 4, 4), 128, np.uint8)
    blue[:, :3, :3] = rows[:, ::2, 1:, 2].transpose(0, 2, 1)
    blue[:, 3, :3] = rows[:, 1::2, 0, 2]
    rows[:, 1::2, 0, 2] = rows[:, ::2, 1, 0]
    issued = np.concatenate((rows, blue[:, None]), axis=1)
    pixels = issued.transpose(0, 2, 1, 3).reshape(-1, 4, 28)
    windows = pixels[..., np.argsort(ORDER)].reshape(-1, 4, 7, 4).transpose(0, 2, 1, 3)
    return phase11.compact(windows.tobytes())


def pack_input(data, model, kind='original'):
    packed = phase11.pack_input(data, model, kind)
    return compact(packed) if model == 'vww' else packed


def rgb_stem(tiles, commands, payload):
    """Update packed input transfers, descriptors and filter term order."""
    def pages(dest):
        return [pc for pc, (op, _, dst, _) in enumerate(commands) if op == 257 and dst == dest]
    weights = pages(0x8000)
    desc = pages(0xc000)
    loads = [pc for pc, (op, _, dst, _) in enumerate(commands) if op == 257 and dst < 0x8000]
    check(len(weights) == len(desc) == len(tiles) and len(loads) == 2, 'VWW RGB transfer count')
    reordered = [phase11.ORDER.index(k) for k in ORDER]
    for (index, first, height), pc in zip(((0, 0, 28), (4, 28, 20)), loads, strict=True):
        tile = tiles[index]
        cfg = bytearray.fromhex(tile['config'])
        _, address, _, n = commands[desc[index]]
        check(n == 24 and payload[address:address+n] == cfg and cfg[0] == 0
              and cfg[4:6] == bytes([5, 2]) and cfg[7] == cfg[9] == 48 and cfg[15] & 0x8f == 128
              and cfg[6] == cfg[8] == height and cfg[12] == 128 and tile['k'] == 28
              and tile['first'] == first*48 and tile['input_ext'] == first*phase11.PITCH
              and tile['input'] == height*phase11.PITCH+phase11.HALO, 'invalid VWW RGB stem')
        cfg[4] = 4
        payload[address:address+n] = cfg
        _, address, _, n = commands[weights[index]]
        check(n == 224, 'VWW RGB weight pitch')
        rows = np.frombuffer(payload[address:address+n], np.uint8).reshape(2, 28, 4)
        check(not rows[:, phase11.ORDER.index(27)].any(), 'nonzero VWW RGB pad weight')
        payload[address:address+n] = rows[:, reordered].tobytes()
        check(commands[pc] == (257, tile['input_ext'], tile['ia'], tile['input']),
              'VWW RGB input transfer')
        tile.update(input_ext=first*PITCH, input=height*PITCH+HALO, config=cfg.hex())
        commands[pc] = (257, tile['input_ext'], tile['ia'], tile['input'])
