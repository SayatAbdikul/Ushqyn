"""Phase 7 Q20 classifier Softmax and score-preserving command tail.

The original HALT becomes a scoreboard checkpoint with the same drain
conditions. The table is then fetched, used and discarded on every inference.
The caller must append the table to the payload and assign a distinct result
buffer. Both output vectors contain only their 2 or 12 valid signed bytes.
"""
import math
import struct

UNIT = 1 << 20
LUT = struct.Struct("<256I")
COMMAND = struct.Struct("<4I")
SRAM = 32768
SDRAM = 8 << 20


def table_bytes(scale: float, beta: float = 1.0) -> bytes:
    """Return little-endian Q20 exp(-delta * scale * beta) for all byte deltas."""
    if not (0 < scale < math.inf and 0 < beta < math.inf):
        raise ValueError("expected positive finite logit scale and beta")
    return LUT.pack(*(round(UNIT * math.exp(-d * scale * beta)) for d in range(256)))


def softmax(scores: bytes, table: bytes) -> bytes:
    """Return probabilities with scale 1/256 and zero point -128."""
    if len(scores) not in (2, 12) or len(table) != LUT.size:
        raise ValueError("expected 2 or 12 signed logits and 1024 table bytes")
    lut = LUT.unpack(table)
    if lut[0] != UNIT or max(lut) > UNIT:
        raise ValueError("invalid Q20 table")
    values = list(memoryview(scores).cast("b"))
    peak = max(values)
    terms = [lut[peak - x] for x in values]
    total = sum(terms)
    return bytes(min(255, (256 * x + total // 2) // total) ^ 128 for x in terms)


def append_softmax(commands: bytes, table_ext: int, probability_ext: int, classes: int) -> bytes:
    """Extend one score-only list. Addresses are byte offsets, not UART addresses."""
    if classes not in (2, 12) or not commands or len(commands) % COMMAND.size:
        raise ValueError("invalid class count or unaligned command list")
    rows = list(COMMAND.iter_unpack(commands))
    if rows[-1] != (0, 0, 0, 0) or any((r[0] & 255) not in (1, 2, 3) for r in rows[:-1]):
        raise ValueError("expected a single score-only list ending with HALT")
    if len(rows) + 5 > 2048:
        raise ValueError("Softmax exceeds command SRAM")
    # Reject intervening RUNs and copies that could have changed the scores.
    tail = next((r for r in reversed(rows[:-1]) if r[0] & 255 != 3), None)
    if tail is None or tail[0] != 1 or tail[3] != classes:
        raise ValueError("final non-wait command must store exactly the class scores")
    _, scores_ext, scores, _ = tail
    if scores % 8 or scores+classes > SRAM:
        raise ValueError("unaligned or out-of-range scratch score address")
    regions = [(scores_ext, classes), (table_ext, LUT.size), (probability_ext, classes)]
    for i, (base, size) in enumerate(regions):
        if base < 0 or base % 8 or base + size > SDRAM:
            raise ValueError("unaligned or out-of-range external address")
        if any(base < b+n and b < base+size for b, n in regions[:i]):
            raise ValueError("overlapping score, table or probability addresses")
    # Scratch contents other than the final class scores are now dead.
    table = 0 if scores >= 1040 else SRAM - 1040
    result = table + LUT.size
    tail_rows = [
        (4, 0, 0, 0),
        (0x101, table_ext, table, LUT.size),
        (5 | (classes << 8), scores, table, result),
        (1, probability_ext, result, classes),
        (0x203, 0, 0, 0),
        (0, 0, 0, 0),
    ]
    return commands[:-COMMAND.size] + b"".join(COMMAND.pack(*r) for r in tail_rows)
