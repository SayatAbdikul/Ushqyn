"""Public entry point. Compilation never loads examples, device counters or a simulator."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from .emit import MODES, emit
from .importer import import_model
from .lower import lower, require
from .scheduler import search
from .verify import verify

IMAGE = '40d7ca429a98b8e359cf3b88cf9cf2622af96538ed2a544dd265e0b567debd06'
CLOCK = 72_000_000
ROOT = Path(__file__).resolve().parents[2]


def compiler_id():
    paths = sorted(Path(__file__).parent.glob('*.py'))
    for name in ('compiler/quantization.py', 'compiler/static_pipeline.py', 'compiler/tflite_int8.py',
                 'tools/phase7/softmax.py', 'tools/phase11/layout.py', 'tools/phase12/layout.py',
                 'tools/phase12/programs.py', 'tools/phase13/layout.py', 'tools/phase14/programs.py'):
        paths.append(ROOT/name)
    return sha256(b''.join(str(p.relative_to(ROOT)).encode()+sha256(p.read_bytes()).digest()
                           for p in paths)).hexdigest()


def compile_model(path, *, runs=1, policy='full', beam=32):
    graph = import_model(path)
    target = lower(graph)
    ranked = search(target, runs=runs, policy=policy, beam=beam)
    failures = []
    for i, plan in enumerate(ranked):
        try:
            bundle = verify(emit(target, plan))
        except ValueError as exc:
            failures.append(str(exc))
            continue
        return graph, bundle, dict(policy=policy, beam=beam, tested=i+1, rejected=failures, candidates=[
            dict(policy=p.policy, cuts=p.cuts, gap=p.gap, objective=p.decision(target,runs)['cycles'])
            for p in ranked])
    raise ValueError(f'no verified schedule within beam {beam}: {failures[0]}')


def describe(graph, bundle, runs):
    g, p = bundle.graph, bundle.plan
    return dict(model=graph.provenance['source_sha256'], compiler=compiler_id(),
                image_sha256=IMAGE, clock_hz=CLOCK, physical_board=False, policy=p.policy,
                input=asdict(g.input), classes=g.classes, scale=g.scale, folds=g.folds,
                output='hardware_softmax' if g.hardware else 'scores_only', logits=bundle.output,
                probabilities=bundle.probability, bytes=len(bundle.payload), hashes=bundle.digest(),
                cuts=p.cuts, gap=p.gap, reuse_weights=p.preload, bias_head=p.bias_head,
                prediction={mode:p.estimate(g,mode) for mode in MODES}, decision=p.decision(g,runs),
                tiles=[dict(layer=t.layer, first=t.first, channels=t.channels, config=t.cfg.hex(),
                            load=t.load, weight_bytes=len(t.weights), transfer_bytes=len(p.loads[i]),
                            page=i%2) for i,t in enumerate(p.tiles)])


def export(path, graph, bundle, runs, log):
    verify(bundle)
    folder = Path(path)
    folder.mkdir(exist_ok=True, parents=True)
    for mode,data in bundle.programs.items():
        (folder/f'{mode}.bin').write_bytes(data)
    (folder/'payload.bin').write_bytes(bundle.payload)
    data = describe(graph, bundle, runs)
    data['search'] = log
    (folder/'manifest.json').write_text(json.dumps(data, sort_keys=True, indent=2)+'\n')
    return data
