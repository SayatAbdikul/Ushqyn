"""Pack VWW stem windows with a shared row between consecutive windows."""
import numpy as np

from tools.phase7.pack_input import pack_input as phase7_pack

# Input and weight permutations match. Eight of the nine top-row terms
# equal the bottom-row terms of the window above. The remaining 12 slots
# hold the middle row, both ninth terms and the original zero-weight pad.
ORDER = (0, 1, 2, 9, 10, 11, 18, 19,
         3, 4, 5, 12, 13, 14, 21, 22, 23, 20, 26, 27,
         6, 7, 8, 15, 16, 17, 24, 25)
PITCH = 12*5*16     # 12 pixel groups, 5 words per group, 4 banks
HALO = PITCH-3*16   # the last group needs only its first two words


def compact(packed):
    """Convert the 48 x 48 original VWW windows to five words per group."""
    x = np.frombuffer(packed, np.uint8).reshape(48, 12, 7, 4, 4)
    pixels = x.transpose(0, 1, 3, 2, 4).reshape(48, 12, 4, 28)
    reordered = pixels[..., ORDER].reshape(48, 12, 4, 7, 4).transpose(0, 1, 3, 2, 4)
    if not np.array_equal(reordered[1:, :, :2], reordered[:-1, :, 5:]):
        raise ValueError('inconsistent VWW window overlap')
    if np.any(reordered[-1, :, 5:] != 128):
        raise ValueError('invalid VWW bottom padding')
    return reordered[:, :, :5].tobytes() + bytes([128])*HALO


def expand(data):
    """Read each seven-word window at its RTL addresses and invert ORDER."""
    if len(data) != 48*PITCH+HALO:
        raise ValueError('invalid compact VWW size')
    words = np.frombuffer(data, np.uint8).reshape(-1, 4, 4)
    base = np.arange(48*12)[:, None]*5
    rows = words[base + (0, 1, 2, 3, 4, 60, 61)]
    pixels = rows.transpose(0, 2, 1, 3).reshape(-1, 4, 28)
    return pixels[..., np.argsort(ORDER)].reshape(-1, 4, 7, 4).transpose(0, 2, 1, 3).tobytes()


def pack_input(data: bytes, model: str, kind: str = 'original') -> bytes:
    """Pack a raw input in the same NHWC or NCHW order as Phase 7."""
    packed = phase7_pack(data, model, kind)
    return compact(packed) if model == 'vww' else packed
