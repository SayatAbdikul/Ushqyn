"""Remove unused KWS spatial work and keep fixed input padding between runs."""
from tools.phase7.compare import check
from tools.phase11.programs import DESC
from tools.phase12.programs import geometry
from tools.phase13.layout import ZERO
from tools.phase14.programs import KWS

# The stem reads 58 rows of 16 bytes. Four padded rows precede the 49
# feature rows. The final five rows (including the replicated right halo)
# contain only the input zero point. Keep them away from all tile outputs
# and the Softmax table at [8192, 9216).
INPUT_BASE = 12288
INPUT_BYTES = 58 * 16
WARM_BYTES = (4 + 49) * 16
PIXELS = 25 * 5
PAIRS = (PIXELS + 1) // 2
QUARTETS = (PIXELS + 3) // 4


def trim_warm_input(commands, inputs):
    """Apply only to the follow-up program after a full input load."""
    check(len(inputs) == INPUT_BYTES and inputs[WARM_BYTES:] == bytes([ZERO]) * (INPUT_BYTES - WARM_BYTES),
          'invalid KWS input padding')
    check(commands and commands[0] == (257, 0, INPUT_BASE, INPUT_BYTES), 'missing primed KWS input')
    commands[0] = (257, 0, INPUT_BASE, WARM_BYTES)


def optimize(commands, payload, tiles, *, repeated):
    """Emit 63 pairs per sparse layer while preserving the four-pixel stride."""
    desc = [addr for op, addr, target, n in commands if op == 257 and target == DESC and n == 24]
    check(len(desc) == len(tiles) == 11 and commands[0] == (257, 0, 0, INPUT_BYTES),
          'unexpected KWS schedule')
    configs = [bytearray.fromhex(t['config']) for t in tiles]
    for i, (addr, cfg, tile) in enumerate(zip(desc, configs, tiles)):
        check(len(cfg) == 24 and addr >= 0 and addr % 8 == 0
              and payload[addr:addr+24] == cfg, 'stale KWS descriptor')
        check(int.from_bytes(cfg[13:15], 'little') * 16 == tile['ia']
              and int.from_bytes(cfg[16:18], 'little') * 16 == tile['oa'], 'invalid KWS buffer')
        if repeated:
            check(tile['oa'] + tile['output'] <= 8192 or tile['oa'] >= INPUT_BASE + INPUT_BYTES,
                  'KWS output overlaps retained data')
        if i not in KWS:
            continue
        # Each descriptor is edited in place. Check no other transfer
        # reads or overwrites any part of the descriptor.
        check(sum(1 for op, a, _, size in commands
                  if op in (1, 257) and a < addr + 24 and a + size > addr) == 1,
              'shared KWS descriptor')
        k = 40 if i == 0 else 64
        check(tile.get('sparse') and tile.get('single_pixel') and tile['retained']
              and cfg[0] == 0 and cfg[4:10] == bytes([k // 4, 16, 25, 5, 25, 5])
              and cfg[12] == (ZERO if i == 0 else 128) and cfg[19] == 128
              and int.from_bytes(cfg[20:], 'little') == 2*QUARTETS - 1, 'invalid KWS sparse tile')
        # The depthwise mask clips reads at the 25x5 border. Global
        # pooling uses K=125 as its independent last-word lane mask.
        consumer = configs[i+1]
        expected = (bytes([2, 1, 0, 0, 16, 16, 25, 5, 1, 1, 125, 0]) if i == KWS[-1] else
                    bytes([1, 1, 1, 1, 16, 16, 25, 5, 25, 5, 9, 0]))
        check(consumer[:12] == expected and consumer[20:] == geometry(consumer)
              and consumer[15] == (1 if i == KWS[-1] else 128) and consumer[19] == 0
              and tile['oa'] == tiles[i+1]['ia'] and tile['output'] == tiles[i+1]['input'] == 8192,
              'unsafe KWS sparse tail consumer')
        # The hardware register stores the last pair index.
        cfg[20:] = (PAIRS - 1).to_bytes(4, 'little')

    if repeated:
        check(tiles[0]['ia'] == 0 and tiles[0]['input'] == INPUT_BYTES
              and all(op != 257 or dst >= INPUT_BASE + INPUT_BYTES or dst + n <= INPUT_BASE
                      for op, _, dst, n in commands[1:]), 'unsafe KWS input retention')
        configs[0][13:15] = (INPUT_BASE // 16).to_bytes(2, 'little')
        commands[0] = (257, 0, INPUT_BASE, INPUT_BYTES)
        tiles[0]['ia'] = INPUT_BASE
    for i in KWS:
        payload[desc[i]:desc[i]+24] = configs[i]
        # Output is the allocated extent, including holes in the last
        # quartet. Only the raw stream gets shorter.
        tiles[i].update(config=configs[i].hex(), raw_bytes=2 * PAIRS * 64)
    return dict(sparse_pairs=PAIRS, omitted_padding_pixels=(4*QUARTETS - 2*PAIRS) * len(KWS),
                retained_input_padding_bytes=INPUT_BYTES - WARM_BYTES if repeated else 0)
