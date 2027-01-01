"""Verify fixtures offline. Only an explicit --port runs a configured 72 MHz Phase 14 board.

A session starts with one real priming inference. Each subsequent fixture must
use the same warm program and model. A failure stops the session without retry.
All counter times exclude UART transfers and any host Softmax.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.phase7.board import BurstTiledClient, PROGRAM, SEQ, checkpoint, load
from tools.phase7.softmax import LUT, table_bytes
from tools.phase14.board import preflight
from tools.phase16.simulate import HZ, validate


def _check(ok, error):
    if not ok:
        raise ValueError(error)


def _probabilities(scores, scale):
    """Q20 Softmax on the actual class count, including scores-only models."""
    table = LUT.unpack(table_bytes(scale))
    values = memoryview(scores).cast('b')
    peak = max(values)
    terms = [table[peak - v] for v in values]
    total = sum(terms)
    return bytes(min(255, (256 * t + total // 2) // total) ^ 128 for t in terms)


def _prepare(paths, session):
    fixtures = validate(paths, session)
    first = fixtures[0].row
    for i, f in enumerate(fixtures):
        r, files = f.row, f.files
        modes = ('warm',) if i and session else (('prime',) if session else ('cold', 'prime'))
        _check(f.mode in modes, 'warm launches require a session with initial priming')
        _check(set(r.get('hashes', {})) == set(files) and r.get('model')
               and isinstance(r.get('score_scale'), (float, int)), 'missing fixture metadata')
        if session:
            _check(all(r[k] == first[k] for k in ('score_scale', 'input_bytes', 'output_ext',
                                                  'probability_ext')), 'incompatible session layout')
        payload = files['payload.bin']
        _check(r['input_bytes'] <= len(payload) and not any(payload[:r['input_bytes']])
               and r['output_ext'] >= len(payload)
               and (not f.full or r['probability_ext'] >= len(payload)), 'unsafe payload layout')
        expected = _probabilities(files['output.bin'], r['score_scale'])
        if f.full:
            _check(expected == files['probabilities.bin'], 'bad Q20 probability oracle')
    return fixtures


def _upload(client, address, data):
    client.write_external(address, data)
    _check(client.read_external(address, len(data)) == data, 'external memory readback failed')


def _execute(client, f, previous):
    """Check every write, replace stale output bytes and issue one launch."""
    r, files = f.row, f.files
    _upload(client, 0, files['input.bin'])
    outputs = [('output.bin', r['output_ext'])]
    if f.full:
        outputs.append(('probabilities.bin', r['probability_ext']))
    for filename, address in outputs:
        _upload(client, address, bytes(x ^ 255 for x in files[filename]))
    _check(checkpoint(client) == previous, 'sequence state changed, start a new session')
    client.write(SEQ, b'\x01')
    status = client.wait_idle(30)
    _check(not any(status[k] for k in ('busy', 'error', 'protocol_errors')), f'bad status {status}')
    regs = client.read(SEQ, 32)
    _check(len(regs) == 32 and regs[:8] == bytes(4) + b'SEQ4', 'bad sequence status')
    elapsed, engine, dma, overlap, index, entry = struct.unpack('<6I', regs[8:])
    score = checkpoint(client)
    _check(entry == 0 and index + 1 == r['command_count'] and 0 < score < elapsed < 2**31
           and min(engine, dma) > 0 and overlap <= min(engine, dma)
           and engine + dma - overlap <= elapsed, 'invalid timing counters')
    actual = [client.read_external(addr, r['classes']) for _, addr in outputs]
    for result, (filename, _) in zip(actual, outputs, strict=True):
        _check(result == files[filename], f'wrong or stale {filename}')
    host_seconds = 0.
    if f.full:
        probabilities = actual[1]
    else:
        start = perf_counter()
        probabilities = _probabilities(actual[0], r['score_scale'])
        host_seconds = perf_counter() - start
    return dict(score_cycles=score, elapsed_cycles=elapsed, engine_cycles=engine, dma_cycles=dma,
                overlap_cycles=overlap, score_ms=score * 1000 / HZ, total_ms=elapsed * 1000 / HZ,
                scores_hex=actual[0].hex(), probabilities_hex=probabilities.hex(),
                host_softmax_seconds=host_seconds)


def _transactions(fixtures, session, client=None):
    # No retained state crosses this function boundary. Every new call resets
    # and loads the device before issuing its first launch.
    rows = []
    previous = 0
    for i, f in enumerate(fixtures):
        reset = not session or i == 0
        row = dict(fixture=f.path.name, model=f.row['model'], mode=f.mode, timer_hz=HZ,
                   physical_board=client is not None, hardware_softmax=f.full,
                   reset=reset, payload_upload=reset, program_upload=reset or i == 1)
        if client is None:
            row.update(status='verified-offline', expected_scores_hex=f.files['output.bin'].hex(),
                       expected_probabilities_hex=_probabilities(
                           f.files['output.bin'], f.row['score_scale']).hex())
        else:
            if reset:
                load(client, f)
                previous = 0
            else:
                code = f.files['commands.bin']
                if i == 1:
                    client.write(PROGRAM, code)
                _check(client.read(PROGRAM, len(code)) == code, 'warm program readback failed')
            row.update(_execute(client, f, previous), status='passed')
            previous = row['score_cycles']
        rows.append(row)
    return rows


def run(paths, *, port=None, session=False):
    """Check every fixture before opening UART. Return one record per input."""
    fixtures = _prepare(paths, session)
    if port is None:
        return _transactions(fixtures, session)
    _check(isinstance(port, str) and port.strip(), 'expected an explicit serial port')
    import serial
    with serial.Serial(port, 750000, timeout=5, write_timeout=5) as uart:
        client = BurstTiledClient(uart)
        preflight(client)
        return _transactions(fixtures, session, client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    parser.add_argument('--session', action='store_true', help='one prime fixture then warm fixtures')
    parser.add_argument('--port', help='open this serial port and run on hardware')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error('choose a new output file to preserve previous evidence')
    rows = run(args.paths, port=args.port, session=args.session)
    data = json.dumps(rows, indent=2, sort_keys=True)
    if args.output:
        with args.output.open('x') as out:
            out.write(data + '\n')
    else:
        print(data)


if __name__ == '__main__':
    main()
