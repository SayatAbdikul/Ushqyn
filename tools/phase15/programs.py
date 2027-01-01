"""Compile cold, priming and steady-state programs for the Phase 14 sequencer."""
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import FILES, Fixture, load_fixtures
from tools.phase7.bundle import save
from tools.phase7.program_limits import validate_program
from tools.phase7.release import check, digest, read, sha
from tools.phase7.softmax import COMMAND, LUT, softmax, table_bytes
from tools.phase14.programs import BIAS, DESC, WEIGHT
from tools.phase14.release import RELEASE as PREVIOUS
from tools.phase15 import kws, vww

MODES = ('cold', 'prime', 'warm')
RETAINED_TABLE = {'kws': 8192, 'vww': vww.TABLE}
RUN = (2, 0, 1 << 31, 0)
MARK = (4, 0, 0, 0)
DRAIN = (515, 0, 0, 0)
HALT = (0, 0, 0, 0)
WAIT_ENGINE = (259, 0, 0, 0)


def remove_waits(code):
    """The Phase 14 sequencer already fences descriptor loads and score stores.

    Only parameter loads may pass a busy engine. The released engine has
    no nonzero error code. Keep the score check and the final DMA fence.
    """
    for pc, cmd in enumerate(code):
        if cmd == WAIT_ENGINE:
            check(pc + 2 < len(code), 'truncated engine wait')
            following = code[pc+1]
            check((following[0] == 257 and following[2:] == (DESC, 24))
                  or (following[0] == 1 and code[pc+2] == MARK), 'unsafe engine wait')
    code[:] = [cmd for cmd in code if cmd != WAIT_ENGINE]


def reserve(payload, code, start, data):
    end = start + len(data)
    check(end <= len(payload) and not any(payload[start:end])
          and all(op not in (1, 257) or a+n <= start or a >= end for op, a, _, n in code),
          'parameter staging overlap')
    payload[start:end] = data


def stage_next(code, payload, model):
    """Stage the next first layer in the unused part of the pool weight page.

    The engine switches pages at every RUN. An odd tile count puts the
    pool and the next inference's first layer in the same physical page.
    The classifier can restore the pool's eight bytes after its launch.
    """
    runs = [i for i, cmd in enumerate(code) if cmd == RUN]
    weights = [i for i, (op, _, d, _) in enumerate(code) if op == 257 and d == WEIGHT]
    check(len(runs) == len(weights) and len(runs) % 2 == 1, 'weight page parity')
    first, pool = weights[0], weights[-2]
    _, w, _, n = code[first]
    _, p, _, m = code[pool]
    check(first < runs[0] and runs[-3] < pool < runs[-2] and m == 8 and
          payload[p:p+m] == bytes([1])*8 and m < n <= 8192, 'unexpected pool page')
    check(all(op != 257 or d >= WEIGHT+n or d+s <= WEIGHT
              for op, _, d, s in code[pool+1:runs[-2]]), 'pool overwrites staged weights')
    addr = 73728 if model == 'kws' else 0x36800
    reserve(payload, code, addr, payload[p:p+m] + payload[w+m:w+n])
    code[pool] = (257, addr, WEIGHT, n)

    # The KWS classifier has time to restore the first four coefficients
    # as well. Place them in the same 64-byte burst as the weight prefix.
    if model == 'kws':
        bias = first+1
        _, b, d, size = code[bias]
        check(d == BIAS and size == 512 and code[bias][0] == 257, 'KWS stem bias')
        addr = 76800
        reserve(payload, code, addr, payload[w:w+m] + payload[b:b+32])
        restore = [(257, addr, WEIGHT, m), (257, addr+m, BIAS, 32)]
    else:
        restore = [(257, w, WEIGHT, m)]
    code[runs[-1]+1:runs[-1]+1] = restore
    return first


def tail(row, mode):
    n, model = row['classes'], row['model']
    table = 0 if mode == 'cold' else RETAINED_TABLE[model]
    score = row['score_sram']
    return [(1, row['output_ext'], score, n), MARK] + (
        [] if mode == 'warm' else [(257, row['table_ext'], table, LUT.size)]
    ) + [(5 | n << 8, score, table, 1024), (1, row['probability_ext'], 1024, n), DRAIN, HALT]


def compile_model(fixture, tiles, repeated):
    """All three variants retain the exact input bytes and both output oracles."""
    row, files = deepcopy(fixture.row), fixture.files.copy()
    model = row['model']
    code = list(COMMAND.iter_unpack(files['commands.bin']))
    payload = bytearray(files['payload.bin'])
    compiler = {'kws': kws, 'vww': vww}[model]
    details = compiler.optimize(code, payload, tiles, repeated=repeated)
    remove_waits(code)
    check(code[-6] == MARK and code[-7][0] == 1 and code[-4][1] == code[-7][2]
          and code[-5] == (257, row['table_ext'], 0, LUT.size), 'classifier tail')
    row['score_sram'] = code[-7][2]
    # Keep the table inside a single SDRAM row. Both output writes end
    # at the last beat of a line, so the controller drains immediately.
    n = row['classes']
    shift = 64 - ((n+7)//8)*8
    row['output_ext'] += shift
    table = row['table_ext']
    check(table+LUT.size == len(payload), 'stale table address')
    pad = -table % 1024
    payload[table:table] = bytes(pad)
    row.update(table_ext=table+pad, probability_ext=len(payload)+shift,
               payload_bytes=len(payload), tile_count=len(tiles))
    row['source'].update(phase=15, optimizations=details)
    code = code[:-7]
    check([payload[a:a+n].hex() for op, a, d, n in code if op == 257 and d == DESC]
          == [tile['config'] for tile in tiles], 'tile descriptor mismatch')
    if repeated:
        first = stage_next(code, payload, model)
    files['payload.bin'] = bytes(payload)
    files['checks.txt'] = checks(row)
    for mode in (('prime', 'warm') if repeated else ('cold',)):
        if mode == 'warm':
            if model == 'kws':
                kws.trim_warm_input(code, files['input.bin'])
                _, b, _, size = code[first+1]
                code[first+1] = (257, b+32, BIAS+32, size-32)
            del code[first]
        commands = code + tail(row, mode)
        program = b''.join(COMMAND.pack(*cmd) for cmd in commands)
        data = {**files, 'commands.bin': program}
        meta = dict(row, mode=mode, command_count=len(commands), command_bytes=len(program),
                    dma_bytes=sum(n for op, _, _, n in commands if op in (1, 257)),
                    hashes={k: digest(v) for k, v in data.items()})
        yield mode, Fixture(meta, data)


def checks(row):
    return f"{row['output_ext']} output.bin\n{row['probability_ext']} probabilities.bin\n".encode()


def check_retention(prime, warm):
    """Verify that the first RUN sees the same weights and biases in both modes."""
    check(all(prime.files[k] == warm.files[k] for k in FILES - {'commands.bin'}),
          'incompatible prime and warm data')
    payload = prime.files['payload.bin']
    banks = [bytearray(10240), bytearray(10240)]
    bank = 0
    expected = None
    for fixture in (prime, warm, warm):
        first = True
        for op, src, dst, n in COMMAND.iter_unpack(fixture.files['commands.bin']):
            if op == 257 and WEIGHT <= dst < BIAS+2048:
                banks[bank][dst-WEIGHT:dst-WEIGHT+n] = payload[src:src+n]
            if op != 2:
                continue
            if first:
                w, b = (2560, 512) if prime.row['model'] == 'kws' else (224, 64)
                stem = banks[bank][:w] + banks[bank][8192:8192+b]
                if expected is None:
                    expected = stem
                check(expected == stem, 'incomplete first layer prefetch')
                first = False
            bank ^= 1


def validate(fixture, mode):
    row, files = fixture.row, fixture.files
    name = row['name']
    program, payload = files['commands.bin'], files['payload.bin']
    check(len(program) <= 4096 and len(program) == row['command_bytes'] == 16*row['command_count'],
          'command RAM overflow or size mismatch')
    validate_program(program, row, fast=True)
    cmds = list(COMMAND.iter_unpack(program))
    n, t = row['classes'], row['table_ext']
    check(mode == row['mode'] and row['source']['phase'] == 15 and n == {'vww': 2, 'kws': 12}[row['model']]
          and len(payload) == row['payload_bytes'] == t+LUT.size and t % 1024 == 0
          and len(files['input.bin']) == row['input_bytes'] <= row['output_ext']
          and row['output_ext']+n <= t and row['probability_ext'] >= len(payload)
          and files['checks.txt'] == checks(row), 'invalid I/O layout '+name)
    table = payload[t:]
    check(table == table_bytes(row['score_scale']) and len(files['output.bin']) == n
          and softmax(files['output.bin'], table) == files['probabilities.bin'], 'output oracle '+name)
    suffix = tail(row, mode)
    body = cmds[:-len(suffix)]
    check(cmds[-len(suffix):] == suffix and body.count(RUN) == row['tile_count'] > 0
          and all(c == RUN or c[0] == 257 for c in body), 'command sequence '+name)
    check(sum(n for op, _, _, n in cmds if op in (1, 257)) == row['dma_bytes'], 'DMA count '+name)
    for op, a, d, size in body:
        if op == 257:
            check(a+size <= t and (a+size <= row['output_ext'] or row['output_ext']+n <= a)
                  and size % 8 == 0 and (d+size <= 32768 or WEIGHT <= d < d+size <= BIAS+2048
                  or (d == DESC and size == 24)), 'unsafe transfer '+name)
    if mode != 'cold':
        lut = RETAINED_TABLE[row['model']]
        if row['model'] == 'kws':
            expected = [(257, 0, kws.INPUT_BASE, kws.INPUT_BYTES)]
            if mode == 'warm':
                kws.trim_warm_input(expected, files['input.bin'])
            check(body[:1] == expected, 'invalid KWS input transfer')
        for op, a, d, size in body:
            if op != 257:
                continue
            if d == DESC:
                cfg = payload[a:a+size]
                d = int.from_bytes(cfg[16:18], 'little') * 16
                pixels = cfg[8]*cfg[9]
                size = n if cfg[19] & 2 else ((pixels+3)//4)*16*cfg[5]
            check(d+size <= lut or d >= lut+LUT.size, 'retained table overwritten')


def load_mode(folder, mode):
    """Validate each command package, including programs that rely on priming."""
    check(mode in MODES, 'unknown mode')
    rows = read(folder/'manifest.json')
    check(len(rows) == (14 if mode == 'cold' else 10), 'fixture count')
    result = {}
    for row in rows:
        name = row['name']
        check(name not in result and Path(name).name == name and name not in ('', '.', '..')
              and (name.startswith('original-') or mode == 'cold' and name.startswith('local-')),
              'invalid fixture name')
        path = folder/name
        files = {k: (path/k).read_bytes() for k in FILES}
        check(row == read(path/'manifest.json') and {k: digest(v) for k, v in files.items()} == row['hashes'],
              'fixture hash mismatch '+name)
        fixture = Fixture(row, files)
        if name.startswith('original-'):
            validate(fixture, mode)
            check(sha(path/'tiles.json') == row['tiles_sha256'], 'tile metadata '+name)
        result[name] = fixture
    if mode == 'cold':
        load_fixtures(folder, fast=True)
    return result


def load_programs(base):
    programs = {mode: load_mode(base/mode, mode) for mode in MODES}
    check(set(programs['warm']) == set(programs['prime']) ==
          {n for n in programs['cold'] if n.startswith('original-')}, 'incomplete retained programs')
    for model in RETAINED_TABLE:
        for mode in MODES:
            group = [f for name, f in programs[mode].items() if name.startswith('original-'+model+'-')]
            for key in ('commands.bin', 'payload.bin'):
                check(len({f.row['hashes'][key] for f in group}) == 1, 'input-dependent schedule')
    for name, prime in programs['prime'].items():
        check_retention(prime, programs['warm'][name])
    return programs


def prepare(reference, base):
    """Derive all programs from the checked Phase 14 compiler output."""
    check(sha(reference/'manifest.json') == read(PREVIOUS/'manifest.json')['inventory_sha256'],
          'wrong Phase 14 inventory')
    inventory = {mode: [] for mode in MODES}

    def emit(mode, fixture, tiles):
        row = fixture.row
        folder = base/mode/row['name']
        folder.mkdir(parents=True, exist_ok=True)
        save(folder/'tiles.json', tiles)
        if row['name'].startswith('original-'):
            row['tiles_sha256'] = sha(folder/'tiles.json')
        for key, data in fixture.files.items():
            (folder/key).write_bytes(data)
        save(folder/'manifest.json', row)
        inventory[mode].append(row)

    for f in load_fixtures(reference, fast=True):
        name = f.row['name']
        tiles = read(reference/name/'tiles.json')
        if name.startswith('local-'):
            emit('cold', f, tiles)
            continue
        for repeated in (False, True):
            layout = deepcopy(tiles)
            for mode, fixture in compile_model(f, layout, repeated):
                emit(mode, fixture, layout)
    for mode in MODES:
        save(base/mode/'manifest.json', inventory[mode])
    return load_programs(base)
