"""Check the frozen Phase 8 baseline, exact outputs and both latency objectives."""
from statistics import mean

from tools.phase7.release import EVIDENCE, ROOT, check, read
from tools.phase8.compare import HZ as CONTROL_HZ, memory_rows, reduction, summarize

HZ = 67_500_000
GOALS = {'kws': 1.8, 'vww': 4.0}
PREVIOUS = ROOT/'hardware/releases/phase8/validation'


def checked_rows(report, inventory, old, *, hz=None, seed=None):
    if hz:
        check(report['clock_hz'] == hz and report['refresh_period_cycles'] == hz//64000,
              'wrong clock or refresh period')
    rows = [r for r in report['results'] if r.get('stall_seed') == seed]
    check(len(rows) == len(inventory) == 14, 'incomplete fixture set')
    result = {r['fixture']: r for r in rows}
    check(set(result) == set(old), 'changed fixture set')
    for item in inventory:
        name = item['name']
        row, ref = result[name], old[name]
        check(row['status'] == 'passed' and row['fixture_files'] == item['hashes']
              and row['tensor_checks'] == 2, 'fixture mismatch '+name)
        check(all(row['fixture_files'][f] == ref['fixture_files'][f]
                  for f in ('input.bin', 'output.bin', 'probabilities.bin'))
              and row['scores_hex'] == ref['scores_hex']
              and row['probabilities_hex'] == ref['probabilities_hex'], 'changed IO '+name)
        engine, dma, overlap = (row[k+'_cycles'] for k in ('engine', 'dma', 'overlap'))
        total, score = row['elapsed_cycles'], row['score_cycles']
        check(0 < overlap <= min(engine, dma) and engine+dma-overlap <= total
              and 0 < score < total and 0 < row['final_write_hold_cycles'] < total-score,
              'invalid overlap or timing '+name)
        if hz:
            accept = row['final_write_accept_cycle']
            check(score < accept and accept+row['final_write_hold_cycles'] <= total
                  and row['refresh_commands'] > 0 and row['queued_cycles'] > 0
                  and row['read_responses'] == row['read_beats']
                  and 8*row['read_beats']+row['strobed_write_bytes'] == item['dma_bytes'],
                  'memory accounting '+name)
    return result


def evaluate(old_inventory, inventory, reports):
    old = memory_rows(read(PREVIOUS/'memory.json'), CONTROL_HZ, old_inventory)
    slow8 = memory_rows(read(PREVIOUS/'slow8.json'), CONTROL_HZ, old_inventory)
    new = checked_rows(reports['memory'], inventory, old, hz=HZ)
    fixed = checked_rows(reports['control'], inventory, old, hz=CONTROL_HZ)
    slow = checked_rows(reports['slow'], inventory, old, hz=HZ)
    bridge = reports['bridge']
    check(len(bridge['results']) == 28 and bridge['aborted_prefetch_beats'] == [1, 37],
          'missing bridge coverage')
    for seed in (0, 6063):
        checked_rows(bridge, inventory, old, seed=seed)
    layers = reports['layers']['results']
    for row, ref in zip(layers, read(EVIDENCE/'layers.json')['results'], strict=True):
        check(row['fixture'] == ref['fixture'] and row['output_sha256'] == ref['expected_sha256']
              and row['tiles'] == len(ref['tiles']) and row['write_bytes'] == ref['summary']['write_bytes'],
              'layer mismatch')
    models = {}
    for model, count in [('kws', 5), ('vww', 3)]:
        names = [f'original-{model}-{i or "pinned"}' for i in range(count)]
        baseline = summarize(old, names, CONTROL_HZ)
        control = summarize(fixed, names, CONTROL_HZ)
        result = summarize(new, names, HZ)
        result['overlap_cycles'] = mean(new[n]['overlap_cycles'] for n in names)
        delayed_old = summarize(slow8, names, CONTROL_HZ)
        delayed_new = summarize(slow, names, HZ)
        target = GOALS[model]
        stretch = baseline['total_ms'] * .70
        models[model] = dict(inputs=names, phase8=baseline, phase9_same_clock=control, phase9=result,
                             goal_ms=target, stretch_ms=stretch, within_goal=result['total_ms'] <= target,
                             within_stretch=result['total_ms'] <= stretch,
                             same_clock_reduction_percent=reduction(baseline, control),
                             reduction_percent=reduction(baseline, result),
                             delayed_phase8=delayed_old, delayed_phase9=delayed_new,
                             delayed_reduction_percent=reduction(delayed_old, delayed_new))
    return dict(physical_board=False, scope='Burst SDRAM simulation through Softmax and write drain',
                delayed_case='Extra 64/80 clocks per ACT and 8/10 per refresh at 54/67.5 MHz',
                tiles=sum(r['tiles'] for r in layers), write_bytes=sum(r['write_bytes'] for r in layers),
                models=models, passed=all(m['within_goal'] and m['within_stretch'] for m in models.values()))
