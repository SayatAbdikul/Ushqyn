"""Score the original inputs through the committed probability write."""
from statistics import mean

from tools.phase7.compare import check, compare, read
from tools.phase7.release import EVIDENCE

HZ = 54_000_000
CONTROL_HZ = 40_500_000


def memory_rows(report, hz, inventory):
    check(report['status'] == 'passed' and report['physical_board'] is False and
          report['clock_hz'] == hz and report['refresh_period_cycles'] == hz // 64000,
          'unexpected memory run or clock')
    rows = {r['fixture']: r for r in report['results']}
    check(len(rows) == len(report['results']) == len(inventory) == 14, 'memory fixture set')
    for item in inventory:
        r = rows[item['name']]
        check(r['status'] == 'passed' and r['fixture_files'] == item['hashes']
              and r['tensor_checks'] == 2 and r['overlap_cycles'] == 0
              and 0 < r['score_cycles'] < r['final_write_accept_cycle'] < r['elapsed_cycles']
              and 0 < r['final_write_hold_cycles'] <= r['elapsed_cycles'] - r['final_write_accept_cycle']
              and r['refresh_commands'] > 0
              and r['read_beats']*8 + r['strobed_write_bytes'] == item['dma_bytes'],
              'invalid result for ' + item['name'])
    return rows


def summarize(rows, names, hz):
    def avg(field):
        return mean(rows[n][field] for n in names)

    score, total = avg('score_cycles'), avg('elapsed_cycles')
    return dict(clock_hz=hz, mean_cycles=total, score_ms=score*1000/hz,
                post_score_ms=(total-score)*1000/hz, total_ms=total*1000/hz,
                engine_cycles=avg('engine_cycles'), dma_cycles=avg('dma_cycles'),
                worst_ms=max(rows[n]['elapsed_cycles'] for n in names)*1000/hz)


def reduction(before, after):
    return 100 * (1 - after['total_ms']/before['total_ms'])


def evaluate(old_inventory, inventory, reports):
    # Reuse the Phase 7 input, output, DMA, and two abstract-memory checks.
    compare(inventory, reports['bridge'], reports['memory'],
            read(EVIDENCE/'reference.json'), HZ)
    old = memory_rows(read(EVIDENCE/'memory.json'), CONTROL_HZ, old_inventory)
    new = memory_rows(reports['memory'], HZ, inventory)
    control = memory_rows(reports['control'], CONTROL_HZ, inventory)
    slow7 = memory_rows(reports['slow7'], CONTROL_HZ, old_inventory)
    slow8 = memory_rows(reports['slow8'], HZ, inventory)
    for item in inventory:
        name = item['name']
        for r in (new[name], control[name], slow7[name], slow8[name]):
            check(all(r[k] == old[name][k] for k in ('scores_hex', 'probabilities_hex'))
                  and r['fixture_files']['input.bin'] == old[name]['fixture_files']['input.bin'],
                  'input or outputs changed for '+name)
    layers = reports['layers']['results']
    for row, oracle in zip(layers, read(EVIDENCE/'layers.json')['results'], strict=True):
        check(row['fixture'] == oracle['fixture'] and row['output_sha256'] == oracle['expected_sha256']
              and row['tiles'] == len(oracle['tiles'])
              and row['write_bytes'] == oracle['summary']['write_bytes'], 'tile trace mismatch')
    models = {}
    for model, count in [('kws', 5), ('vww', 3)]:
        names = [f'original-{model}-{i or "pinned"}' for i in range(count)]
        baseline = summarize(old, names, CONTROL_HZ)
        fixed = summarize(control, names, CONTROL_HZ)
        result = summarize(new, names, HZ)
        delayed_old = summarize(slow7, names, CONTROL_HZ)
        delayed_new = summarize(slow8, names, HZ)
        target = baseline['total_ms'] * 0.70
        models[model] = dict(inputs=names, phase7=baseline, phase8_same_clock=fixed,
                             phase8=result, target_ms=target,
                             same_clock_reduction_percent=reduction(baseline, fixed),
                             reduction_percent=reduction(baseline, result),
                             within_target=result['total_ms'] <= target,
                             delayed_phase7=delayed_old, delayed_phase8=delayed_new,
                             delayed_reduction_percent=reduction(delayed_old, delayed_new))
    return dict(physical_board=False, scope='Burst SDRAM simulation through Softmax and write drain',
                delayed_case='Extra 48/64 clocks per ACT and 6/8 per refresh at 40.5/54 MHz',
                tiles=sum(r['tiles'] for r in layers), write_bytes=sum(r['write_bytes'] for r in layers),
                models=models, passed=all(m['within_target'] for m in models.values()))
