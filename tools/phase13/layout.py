"""Lossless input windows for the Phase 13 first layers."""
import numpy as np

from tools.phase7.pack_input import pack_input as windows
from tools.phase7.release import check
from tools.phase11.layout import expand as full_windows
from tools.phase12.layout import ORDER, rgb_stem as phase12_stem
from tools.phase12.layout import compact as phase12_rgb

PITCH = 12*48
HALO = PITCH
ZERO = 83


def kws_rows(packed):
    """Keep each padded feature row once. Append the first window
    of the following output row to serve pairs across the right edge.
    """
    x = np.frombuffer(packed, np.uint8).reshape(32, 10, 4, 4)
    strips = x.transpose(0, 2, 1, 3).reshape(128, 10, 4)
    rows = np.full((60, 16), ZERO, np.uint8)
    for i in range(125):
        r, c = divmod(i, 5)
        rows[2*r:2*r+10, 2*c:2*c+4] = strips[i]
    rows[:-2, 12:] = rows[2:, :4]
    data = rows[:58].tobytes()
    check(expand_kws(data) == packed, 'inconsistent KWS row overlap')
    return data


def expand_kws(data):
    rows = np.frombuffer(data, np.uint8).reshape(58, 16)
    check(np.array_equal(rows[:-2,12:], rows[2:,:4]) and np.all(rows[-2:,12:] == ZERO),
          'KWS border mismatch')
    x = np.full((128, 10, 4), ZERO, np.uint8)
    for i in range(125):
        r, c = divmod(i, 5)
        x[i] = rows[2*r:2*r+10, 2*c:2*c+4]
    return x.reshape(32,4,10,4).transpose(0,2,1,3).tobytes()


def rgb_rows(packed):
    """Store each 2x8 RGB block in three 128-bit rows.

    Each even pixel shares a word with red from its right neighbor.
    The second row rotates by two banks. The remaining green and blue
    bytes share the third vector with a conflict-free neighbor read.
    """
    pixels = np.frombuffer(full_windows(packed), np.uint8).reshape(48,12,7,4,4)
    rgb = pixels.transpose(0,1,3,2,4).reshape(48,12,4,28)[..., ORDER[:16]]
    block = np.empty((49,12,3,4,4),np.uint8)
    block[-1] = 128
    block[:-1,:,0] = rgb[...,:4]
    block[:-1,:,1] = np.roll(rgb[...,8:12],2,axis=2)
    block[:-1,:,2,:2] = rgb[...,12:14].reshape(48,12,2,4)
    block[:-1,:,2,2:] = rgb[...,4:6].reshape(48,12,2,4)
    data = block.tobytes()
    check(expand_rgb(data) == phase12_rgb(packed), 'RGB window mismatch')
    return data


def expand_rgb(data):
    """Rebuild the Phase 12 input, including the bottom halo."""
    from tools.phase11.layout import compact
    block = np.frombuffer(data,np.uint8).reshape(49,12,3,4,4)
    check(np.all(block[-1] == 128), 'RGB border mismatch')
    rgb = np.empty((49,12,2,4,6),np.uint8)
    rgb[:,:,0,:,:4] = block[:,:,0]
    rgb[:,:,1,:,:4] = np.roll(block[:,:,1],2,axis=2)
    rgb[:,:,0,:,4:] = block[:,:,2,2:].reshape(49,12,4,2)
    rgb[:,:,1,:,4:] = block[:,:,2,:2].reshape(49,12,4,2)
    rows = rgb.transpose(0,2,1,3,4).reshape(98,48,6)
    right = np.full((98,48,3),128,np.uint8)
    right[:,:-1] = rows[:,1:,:3]
    line = np.concatenate((rows,right),axis=2)
    out = np.full((48,48,28),128,np.uint8)
    for i in range(3):
        for c in range(3):
            out[:,:,9*c+3*i:9*c+3*i+3] = line[i:i+96:2,:,c::3]
    out[:,:,27] = 128
    old = out.reshape(48,12,4,7,4).transpose(0,1,3,2,4).tobytes()
    return phase12_rgb(compact(old))


def pack_input(data, model, kind='original'):
    old = windows(data, model, kind)
    if model == 'kws':
        return kws_rows(old) if kind == 'original' else old
    from tools.phase11.layout import compact
    return rgb_rows(compact(old))


def rgb_stem(tiles, commands, payload):
    phase12_stem(tiles, commands, payload)
    loads = [pc for pc,(op,_,dst,_) in enumerate(commands) if op == 257 and dst < 0x8000]
    desc = [a for op,a,dst,n in commands if op == 257 and dst == 0xc000]
    for (i, first, height), pc in zip(((0,0,28),(4,28,20)), loads, strict=True):
        tile = tiles[i]
        cfg = bytearray.fromhex(tile['config'])
        cfg[4] = 3
        payload[desc[i]:desc[i]+24] = cfg
        tile.update(config=cfg.hex(),input_ext=first*PITCH,input=height*PITCH+HALO)
        commands[pc] = (257, tile['input_ext'], tile['ia'], tile['input'])
