"""Measure Phase 10 against the exact Phase 9 programs at the same clock."""
from statistics import mean

from tools.phase7.release import EVIDENCE, ROOT, check, read
from tools.phase8.compare import reduction, summarize
from tools.phase9.compare import HZ, checked_rows

GOALS = {'kws': 0.95, 'vww': 2.5}
PREVIOUS = ROOT/'hardware/releases/phase9/validation'


def evaluate(inventory, reports):
    baseline = read(PREVIOUS/'memory.json')
    refs = {r['fixture']: r for r in baseline['results']}
    old = checked_rows(baseline, inventory, refs, hz=HZ)
    delayed = checked_rows(read(PREVIOUS/'slow.json'), inventory, old, hz=HZ)
    new = checked_rows(reports['memory'], inventory, old, hz=HZ)
    short = checked_rows(reports['control'], inventory, old, hz=HZ)
    slow = checked_rows(reports['slow'], inventory, old, hz=HZ)
    for name, row in new.items():
        check(row['read_bursts'] < short[name]['read_bursts']
              and row['elapsed_cycles'] < short[name]['elapsed_cycles'], 'read burst control '+name)
        for field in ('engine_cycles', 'read_beats', 'write_beats', 'strobed_write_bytes'):
            check(row[field] == short[name][field] == slow[name][field], 'changed work '+name)
    bridge = reports['bridge']
    check(len(bridge['results']) == 28 and bridge['aborted_prefetch_beats'] == [1, 37],
          'missing bridge coverage')
    for seed in (0, 6063):
        checked_rows(bridge, inventory, old, seed=seed)
    layers = reports['layers']['results']
    for row, ref in zip(layers, read(EVIDENCE/'layers.json')['results'], strict=True):
        check(row['fixture'] == ref['fixture'] and row['output_sha256'] == ref['expected_sha256']
              and row['tiles'] == len(ref['tiles']) and row['write_bytes'] == ref['summary']['write_bytes']
              and 0 < row['engine_cycles'] < new[row['fixture']]['engine_cycles'], 'layer mismatch')
    models = {}
    for model, count in [('kws', 5), ('vww', 3)]:
        names = [f'original-{model}-{i or "pinned"}' for i in range(count)]

        def stats(rows):
            result = summarize(rows, names, HZ)
            for key in ('overlap_cycles', 'read_bursts'):
                result[key] = mean(rows[n][key] for n in names)
            return result

        before, control, after = stats(old), stats(short), stats(new)
        slow_before, slow_after = stats(delayed), stats(slow)
        goal = GOALS[model]
        limit = before['total_ms'] * 0.70
        models[model] = dict(inputs=names, phase9=before, single_line=control, phase10=after,
                             goal_ms=goal, stretch_ms=limit, within_goal=after['total_ms'] <= goal,
                             within_stretch=after['total_ms'] <= limit,
                             reduction_percent=reduction(before, after),
                             delayed_phase9=slow_before, delayed_phase10=slow_after,
                             delayed_reduction_percent=reduction(slow_before, slow_after))
    return dict(physical_board=False, scope='Burst SDRAM simulation through Softmax and write drain',
                control='Phase 10 with DMA read hint masked to force 64-byte reads',
                delayed_case='Extra 80 clocks per ACT and 10 per refresh at 67.5 MHz',
                tiles=sum(r['tiles'] for r in layers), write_bytes=sum(r['write_bytes'] for r in layers),
                models=models, passed=all(m['within_goal'] and m['within_stretch'] for m in models.values()))
