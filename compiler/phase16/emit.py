"""Encode one schedule for independent or repeated inference on the unchanged image."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

from .lower import W, B, DESC, ACT, align, require
from .reference import reference, probabilities
from tools.phase7.softmax import COMMAND, SDRAM, table_bytes

TABLE = ACT - 1024
MODES = ('cold', 'prime', 'warm')


@dataclass(frozen=True)
class Bundle:
    graph: object
    plan: object
    programs: dict
    payload: bytes
    output: int
    probability: int | None
    table: int
    result: int

    def digest(self):
        return {k:sha256(v).hexdigest() for k, v in dict(payload=self.payload, **self.programs).items()}


def emit(graph, plan):
    tiles = plan.tiles
    n = graph.classes
    inp = max(t.load[0]+t.load[1] for t in tiles if t.load)
    payload = bytearray(inp)
    offsets = {}

    def add(blob, alignment=8, offset=0):
        key = blob, alignment, offset
        if key not in offsets:
            addr = align(len(payload)+offset, alignment)-offset
            payload.extend(bytes(addr-len(payload))+blob)
            offsets[key] = addr
        return offsets[key]

    table = TABLE if plan.reserve else (0 if tiles[-1].oa >= 1024 else TABLE)
    result = 1024 if abs(tiles[-1].oa-1024) >= 16 else 2048
    lut = add(table_bytes(graph.scale), 1024) if graph.hardware else None
    prefix = plan.bias_head
    if plan.preload:
        head = add(plan.loads[0][:8]+tiles[0].coeff[:prefix], 64)
    code = {}
    for mode in MODES:
        warm = mode == 'warm'
        ops = []
        rgb = graph.input.layout == 'rgb'
        for i,t in enumerate(tiles):
            if not i and not rgb:
                ops.append((257, 0, t.ia, plan.input_size(graph, warm)))
            w = plan.weights(i, mode)
            if w:
                ops.append((257, add(w, 1024 if len(w) >= 1024 else 64), W, len(w)))
            skip = prefix if warm and not i else 0
            addr = add(t.coeff+t.cfg, 64, len(t.coeff)-32)
            ops.append((257, addr+skip, B+skip, len(t.coeff)-skip))
            ops.append((257, addr+len(t.coeff), DESC, 24))
            if rgb and t.load:
                ops.append((257, t.load[0], t.ia, t.load[1]))
            ops.append((2, 0, 1 << 31, 0))
        if plan.preload and mode != 'cold':
            ops.append((257, head, W, 8))
            if prefix:
                ops.append((257, head+8, B, prefix))
        code[mode] = ops
    score = align(len(payload), 64) + (-align(n,8))%64
    prob = score + 64 if graph.hardware else None
    require((prob or score)+n <= SDRAM, 'model payload exceeds external memory')
    programs = {}
    for mode,ops in code.items():
        ops.extend([(1, score, tiles[-1].oa, n), (4, 0, 0, 0)])
        if graph.hardware:
            if mode != 'warm' or not plan.reserve:
                ops.append((257, lut, table, 1024))
            ops.extend([(5 | n << 8, tiles[-1].oa, table, result),
                        (1, prob, result, n), (515, 0, 0, 0)])
        ops.append((0, 0, 0, 0))
        require(len(ops) <= 256, 'program exceeds 4096-byte command memory')
        programs[mode] = b''.join(COMMAND.pack(*op) for op in ops)
    return Bundle(graph, plan, programs, bytes(payload), score, prob, table, result)


def write_fixture(folder, graph, bundle, mode, raw, values=None):
    """Write an executable fixture. Expected values are used only by the checker."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    if values is None:
        values = reference(graph, raw)
    logits = values[graph.outputs[0]].tobytes()
    data = bundle.graph.input.pack(raw)
    code = bundle.programs[mode]
    files = {'commands.bin':code, 'payload.bin':bundle.payload, 'input.bin':data, 'output.bin':logits}
    checks = f'{bundle.output} output.bin\n'
    if bundle.graph.hardware:
        files['probabilities.bin'] = probabilities(graph, logits)
        checks += f'{bundle.probability} probabilities.bin\n'
    else:
        require(not (folder/'probabilities.bin').exists(), 'stale probability output in scores-only folder')
    files['checks.txt'] = checks.encode()
    for name, value in files.items():
        (folder/name).write_bytes(value)
    meta = dict(name=folder.name, mode=mode, model=graph.provenance['source_sha256'],
                classes=bundle.graph.classes, score_scale=bundle.graph.scale, command_count=len(code)//16,
                input_bytes=len(data), output_ext=bundle.output, probability_ext=bundle.probability,
                hashes={f:sha256(data).hexdigest() for f,data in files.items()})
    (folder/'manifest.json').write_text(json.dumps(meta, sort_keys=True, indent=2)+'\n')
    return folder
