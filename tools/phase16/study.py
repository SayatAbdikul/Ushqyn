"""Measure the session decision and scheduling ablations on the same inputs.

All timings are on-device start-to-HALT cycles. A scores-only model excludes
host Softmax. Cold totals replay the measured reset cost of each distinct
input. A retained session uses a real priming run and changing warm inputs
on one simulated device. Its prefixes share exactly the same execution.
"""
from hashlib import sha256
from pathlib import Path
from statistics import mean

from compiler.phase16.emit import emit, write_fixture
from compiler.phase16.lower import require
from compiler.phase16.reference import reference
from compiler.phase16.scheduler import POLICIES, search
from compiler.phase16.verify import verify
from tools.phase16.simulate import run


def _loss(chosen, best):
    return dict(regret_cycles=chosen-best, regret_pct=100*(chosen-best)/best)


def _decision(prediction, cold, retained):
    measured = {'cold': cold}
    if retained is not None:
        measured['retained'] = retained
    selected = prediction['selected']
    best = min(measured, key=measured.get)
    return dict(runs=prediction['runs'], predicted=prediction, measured=measured,
                best=best, selected=selected, selected_cycles=measured[selected],
                **_loss(measured[selected], measured[best]))


def _rank(rows):
    """Compare the estimated best policy with the best measured selection."""
    predicted = min(rows, key=lambda p: rows[p]['predicted']['cycles'])
    actual = min(rows, key=lambda p: rows[p]['selected_cycles'])
    return dict(predicted_policy=predicted, measured_policy=actual,
                **_loss(rows[predicted]['selected_cycles'], rows[actual]['selected_cycles']))


class _Study:
    def __init__(self, graph, target, raws, work):
        self.graph, self.target, self.raws = graph, target, raws
        self.work = Path(work)
        self.values = {x: reference(graph, x) for x in dict.fromkeys(raws)}
        self.bundles = {}
        self.traces = {}

    def compile(self, policy, length):
        key = policy, length
        if key not in self.bundles:
            plan = search(self.target, runs=length, policy=policy)[0]
            self.bundles[key] = verify(emit(self.target, plan))
        return self.bundles[key]

    def measure(self, bundle, length, *, session=False, delayed=False):
        # All callers use the same prefix of the same array. Reuse a prefix
        # only if the uploaded payload, executed programs and protocol match.
        hashes = bundle.digest()
        modes = ('prime', 'warm') if session else ('cold',)
        key = (session, delayed, hashes['payload'], *(hashes[m] for m in modes))
        sequence = [self.raws[j % len(self.raws)] for j in range(length)]
        inputs = sequence if session else list(dict.fromkeys(sequence))
        record = self.traces.get(key)
        if record is None or record['launches'] < len(inputs):
            folder = self.work/f'run-{len(self.traces)}'
            fixtures = []
            for j, data in enumerate(inputs):
                mode = modes[int(session and j > 0)]
                fixtures.append(write_fixture(folder/f'{j}-{mode}', self.graph, bundle, mode,
                                              data, self.values[data]))
            rows = run(fixtures, session=session, delayed=delayed)
            require(len(rows) == len(inputs), 'missing simulation rows')
            record = dict(session=session, delayed=delayed, launches=len(rows),
                          payload=hashes['payload'], programs={m: hashes[m] for m in modes},
                          score_cycles=[r['score_cycles'] for r in rows],
                          elapsed_cycles=[r['elapsed_cycles'] for r in rows])
            self.traces[key] = record
        cycles = record['elapsed_cycles']
        if session:
            return cycles[:length]
        lookup = dict(zip(inputs, cycles[:len(inputs)], strict=True))
        return [lookup[x] for x in sequence]

    def evaluate(self, policy, length, runs):
        bundle = self.compile(policy, length)
        count = runs if length == 'stream' else length
        cold = self.measure(bundle, count)
        retained = self.measure(bundle, count, session=True) if bundle.plan.reserve else None
        if length == 'stream':
            # Exclude priming and the corresponding first cold input.
            reduce = lambda xs: mean(xs[1:])
        else:
            reduce = sum
        predicted = bundle.plan.decision(self.target, length)
        row = _decision(predicted, reduce(cold), None if retained is None else reduce(retained))
        row.update(binaries=bundle.digest(), cuts=bundle.plan.cuts)
        return row


def study(g, tg, raws, work, runs=24):
    """Return JSON-compatible cycle counts, predictions and paired regrets."""
    require(type(runs) is int and runs >= 2, 'study requires at least two runs')
    raws = list(raws)[:runs]
    require(len(raws) >= 2 and all(isinstance(x, bytes) for x in raws) and raws[0] != raws[1],
            'provide at least two different raw input byte strings')
    s = _Study(g, tg, raws, work)
    lengths = sorted({1, 2, min(6, runs), runs}, reverse=True)
    # Run the longest sequence first to reuse observations for shorter prefixes.
    sessions = [s.evaluate('full', n, runs) for n in lengths]
    stream = s.evaluate('full', 'stream', runs)
    policies = {}
    for policy in POLICIES:
        row = s.evaluate(policy, 2, runs)
        bundle = s.compile(policy, 2)
        slow = s.measure(bundle, 1, delayed=True)[0]
        row['delayed_cold'] = dict(measured=slow,
                                   predicted=bundle.plan.estimate(tg, 'cold', delayed=True)['total'])
        policies[policy] = row
    return dict(units='device cycles through HALT', hardware_softmax=tg.hardware,
                cold_method='repeat one measured reset run per distinct input',
                retained_method='one simulated session per binary, with shared prefixes',
                inputs_sha256=[sha256(x).hexdigest() for x in raws],
                sessions=sessions[::-1], stream=stream, stream_samples=runs-1,
                ablations=policies, rank_loss=_rank(policies),
                simulations=list(s.traces.values()))
